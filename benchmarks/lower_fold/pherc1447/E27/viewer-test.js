const fs=require('fs'), vm=require('vm'), assert=require('assert');
const html=fs.readFileSync('visor.html','utf8'), script=html.split('<script>')[1].split('</script>')[0];
let nodes={};
function element(id){return {id,style:{},children:[],clientWidth:720,clientHeight:520,naturalWidth:750,naturalHeight:700,complete:true,add(node){this.children.push(node)},append(node){this.children.push(node)},replaceChildren(){this.children=[]},querySelectorAll(){return []},scrollTo(x,y){assert(Number.isFinite(x+y))}}}
const document={getElementById(id){return nodes[id]??=element(id)},createElement:element};
const context={document,window:{addEventListener(){}},Option:class {constructor(label,value){this.label=label;this.value=value}}};
const mode=document.getElementById('mode');mode.value='uv';vm.runInNewContext(script,context);
assert.strictEqual(nodes.sel.children.length,41);assert(nodes.note.textContent.includes('0,79'));
let count=0;
for(const m of ['uv','seam','arap','cuts','dist','fiber']){
 mode.value=m; mode.onchange();
 for(const item of nodes.sel.children){
   nodes.sel.value=item.value;nodes.sel.onchange();
   for(const key of ['i0','i1'])assert(fs.existsSync(nodes[key].src));
   for(const item of nodes.links.children)assert(fs.existsSync(item.href));
   nodes.zoom.value='2';nodes.zoom.onchange();if(!nodes.go.disabled)nodes.go.onclick();
   if(m==='seam'||m==='cuts'){
    for(const pair of nodes.pair.children){
      nodes.pair.value=pair.value;nodes.pair.onchange();
      for(let t=0;t<=100;t++){nodes.along.value=t;nodes.along.oninput();assert(!nodes.readout.textContent.includes('NaN'));assert(nodes.pos.textContent.includes('XYZ'))}
    }
   }
   count++;
 }
}
assert.strictEqual(count,54);console.log('All 54 comparisons, local images and links passed in a simulated DOM.');
