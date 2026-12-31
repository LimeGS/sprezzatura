// Internal to field.cu. The host builds P and P^T A P once. All V-cycle
// operations, including the terminal triangular solves, stay on the device.
struct SparseView {
    const size_t *offset, *column;
    const double* coefficient;
    __device__ double row(size_t i,const double* x) const {
        double v=0;
        for (auto j=offset[i];j<offset[i+1];++j)
            v=valid(v+product(coefficient[j],x[column[j]]));
        return v;
    }
};

using CsrMatrix=wf::detail::CsrMatrix;
struct DeviceMatrix {
    Buffer<size_t> offset,column;
    Buffer<double> coefficient;
    explicit DeviceMatrix(const CsrMatrix& a)
        : offset(a.row_ptr),column(a.col_idx),coefficient(a.values) {}
    SparseView view() const { return {offset.get(),column.get(),coefficient.get()}; }
};

__global__ void sparse_product(size_t n,SparseView a,const double* x,double* y,bool add) {
    for (auto i=first();i<n;i+=step()) y[i]=valid((add ? y[i] : 0.)+a.row(i,x));
}

__global__ void mg_residual(size_t n,SparseView a,const double* b,const double* x,double* r) {
    for (auto i=first();i<n;i+=step()) r[i]=valid(b[i]-a.row(i,x));
}

__global__ void mg_smooth(size_t n,const double* scale,double omega,const double* r,double* x) {
    for (auto i=first();i<n;i+=step()) x[i]=valid(x[i]+product(omega,product(scale[i],r[i])));
}

__device__ double mg_quotient(double v,double d) {
    const double q=valid(v/d);
    return q==0 && v!=0 ? CUDART_NAN : q;
}

__global__ void mg_terminal(size_t n,const double* lower,const double* b,double* x) {
    for (size_t i=0;i<n;++i) {
        double v=b[i];
        for (size_t j=0;j<i;++j) v=valid(v-product(lower[i*n+j],x[j]));
        x[i]=mg_quotient(v,lower[i*n+i]);
    }
    for (size_t i=n;i--;) {
        double v=x[i];
        for (size_t j=i+1;j<n;++j) v=valid(v-product(lower[j*n+i],x[j]));
        x[i]=mg_quotient(v,lower[i*n+i]);
    }
}

__global__ void mg_diagonal(size_t n,const double* diagonal,const double* b,double* x) {
    for (auto i=first();i<n;i+=step()) x[i]=mg_quotient(b[i],diagonal[i]);
}

__global__ void mg_pack(size_t n,const size_t* indices,const double* r,double* b) {
    for (auto i=first();i<n;i+=step()) b[i]=r[indices[i]];
}
__global__ void mg_unpack(size_t n,const size_t* indices,const double* x,double* z) {
    for (auto i=first();i<n;i+=step()) z[indices[i]]=x[i];
}

class DeviceCycle final : public wf::detail::GeometricSink {
    static CsrMatrix transpose(const CsrMatrix& p,size_t n) {
        CsrMatrix t;
        t.row_ptr.assign(n+1,0);
        t.cols=p.rows();
        for (size_t col:p.col_idx) ++t.row_ptr[col+1];
        for (size_t j=0;j<n;++j) t.row_ptr[j+1]+=t.row_ptr[j];
        t.col_idx.resize(p.nnz());
        t.values.resize(p.nnz());
        Indices cursor=t.row_ptr;
        for (size_t i=0;i<p.rows();++i) {
            for (size_t e=p.row_ptr[i];e<p.row_ptr[i+1];++e) {
                const auto pos=cursor[p.col_idx[e]]++;
                t.col_idx[pos]=i;
                t.values[pos]=p.values[e];
            }
        }
        return t;
    }
    struct Level {
        const size_t n,m;
        const double omega;
        DeviceMatrix a,p,pt;
        Buffer<double> scale,r,rhs,correction;
        Level(const CsrMatrix& matrix,const CsrMatrix& transfer,const wf::Vector& inverse,double upper,size_t count)
            : n(matrix.rows()),m(count),omega(wf::arithmetic::divide(1,upper)),
              a(matrix),p(transfer),pt(transpose(transfer,count)),scale(inverse),r(n),rhs(m),correction(m) {}
        void residual(const double* b,const double* x) {
            mg_residual<<<blocks(n),threads>>>(n,a.view(),b,x,r.get());
        }
        void smooth(const double* b,double* x) {
            residual(b,x);
            mg_smooth<<<blocks(n),threads>>>(n,scale.get(),omega,r.get(),x);
        }
    };
    std::vector<std::unique_ptr<Level>> levels;
    std::optional<Buffer<double>> factor;
    bool diagonal=false;
    size_t free_count=0;
    std::optional<Buffer<size_t>> indices;
    std::optional<Buffer<double>> rhs,correction;
    Buffer<double> z;

    void level(const CsrMatrix& a,const CsrMatrix& p,const wf::Vector& inverse,double upper,size_t n) override {
        levels.push_back(std::make_unique<Level>(a,p,inverse,upper,n));
    }
    void terminal(const std::vector<wf::Vector>& lower,const wf::Vector& d) override {
        diagonal=!d.empty();
        wf::Vector data(d);
        for (const auto& row:lower) data.insert(data.end(),row.begin(),row.end());
        factor.emplace(data);
    }
    void cycle(size_t k,size_t n,const double* b,double* x) {
        if (k==levels.size()) {
            if (diagonal) mg_diagonal<<<blocks(n),threads>>>(n,factor->get(),b,x);
            else mg_terminal<<<1,1>>>(n,factor->get(),b,x);
            return;
        }
        auto& l=*levels[k];
        check(cudaMemsetAsync(x,0,n*sizeof(double)));
        l.smooth(b,x);
        l.residual(b,x);
        sparse_product<<<blocks(l.m),threads>>>(l.m,l.pt.view(),l.r.get(),l.rhs.get(),false);
        cycle(k+1,l.m,l.rhs.get(),l.correction.get());
        sparse_product<<<blocks(n),threads>>>(n,l.p.view(),l.correction.get(),x,true);
        l.smooth(b,x);
    }
public:
    DeviceCycle(const wf_field_input_v1& input,const wf::FieldSystem& host,
                wf_field_preconditioner_v1& metadata):z(input.nodes) {
        Indices free;
        auto a=wf::detail::field_matrix(input,host,free,metadata);
        free_count=free.size();
        if (!free_count) return;
        indices.emplace(free);
        rhs.emplace(free_count);
        correction.emplace(free_count);
        check(cudaMemset(z.get(),0,input.nodes*sizeof(double)));
        wf::detail::geometric_cycle(std::move(a),
            {input.shape_zyx[0],input.shape_zyx[1],input.shape_zyx[2]},std::move(free),this);
    }
    const double* apply(const double* r) {
        require(free_count,"no free nodes in CUDA V-cycle");
        mg_pack<<<blocks(free_count),threads>>>(free_count,indices->get(),r,rhs->get());
        cycle(0,free_count,rhs->get(),correction->get());
        mg_unpack<<<blocks(free_count),threads>>>(free_count,indices->get(),correction->get(),z.get());
        check(cudaGetLastError());
        return z.get();
    }
};
