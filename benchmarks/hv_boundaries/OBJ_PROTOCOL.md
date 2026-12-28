# Whole OBJ test protocol

Compare the unmodified public normalized PHerc1447 OBJ for segment
20250502182142-auto_grown_20250502161324419 with a single E6 pass.
Retain all vertices and face references. Use the full 8.64 µm CT array
and the WSM-only field. Estimate area-weighted normals once and orient
them toward increasing W. Measure displacements on the original normal.
Use the existing CT half-height reference on visible profiles selected
before scoring and report coverage, MAE, median, P95 and within-one-voxel
rate. Include the fixed-80 sensitivity. Do not select new points after
correction. Report exclusions and face regressions. Keep the prior model
frozen. This is an alignment proxy on one complete segment.

Verify local and remote results, cache-only replay and changed block size.
Separate transfer time from warm CLI wall time and peak RSS. Check seams,
negative indices, multiple face sizes, malformed data, failure isolation,
input preservation and compatibility with the native patch config.
