# Apply the same limits to each individual band and delivered raster tile.
$m[0] as $atlas | $layout[0] as $placement | $audits[0] as $tiles |
{median:0.01,p95:0.02,peak:0.10,angle_deg:5,z_p95_px:1,join_p95_px:0.02} as $limit |
(.z_bands // [(.fibre_align + .joint_checks + {band_id:0})]) as $bands |
[
  if .partial_mesh==true then "Partial mesh omitted Z bands above 16M vertices" else empty end,
  if $placement.atlas_contacts and $placement.atlas_contacts.status!="NUMERICAL_CHECKS_PASSED"
    then "Cross-tile 3D contact failure" else empty end,
  if $placement.hybrid then "Review hybrid raster" else empty end,
  if $placement.hybrid and $placement.hybrid.post_track_cut and
     ($placement.hybrid.post_track_cut.status!="VALID_CUT" or $placement.hybrid.post_track_cut.single_component_bridges_all!=true)
    then "Post-tracking hybrid cut lacks single spanning component" else empty end,
  if $placement.material then "Review experimental CT surfaces" else empty end,
  if $placement.tracking and $placement.tracking.tracked!=$placement.tracking.covered
    then "Incomplete CT and fibre tracking" else empty end,
  if $placement.tracking and $placement.tracking.post_track_cut and
     ($placement.tracking.post_track_cut.status!="VALID_CUT" or $placement.tracking.post_track_cut.single_component_bridges_all!=true)
    then "Post-tracking cut lacks single spanning component" else empty end,
  if .joint_checks.uv_checked_per_band!=true then "Unchecked UV overlap" else empty end,
  if .joint_checks.local_calibration and (.joint_checks.accepted_probes // 0)==0
    then "No supported CT pitch measurements" else empty end,
  if .joint_checks.border_weight>0 and (.joint_checks.border_faces // 0)==0
    then "No shared boundary constraints" else empty end,
  if $placement.cut.mode=="auto" and $placement.cut.selected_eligible!=true
    then "No eligible automatic cut" else empty end,
  if $placement.zero_layer_round_trip!=true then "Missing reassembly check" else empty end,
  ($bands[] | "Band \(.band_id)" as $id |
    if $atlas.local_calibration and (.accepted_probes // 0)==0
      then "\($id) lacks supported CT pitch measurements" else empty end,
    if $atlas.fibre_align.border_weight>0 and (.border_faces // 0)==0
      then "\($id) lacks shared boundary constraints" else empty end,
    if .components!=1 then "\($id) has disconnected charts" else empty end,
    if .converged!=true or .flipped_faces!=0 then "\($id) SLIM failure" else empty end,
    if .h_faces<=0 or .v_faces<=0 then "\($id) lacks local H/V evidence" else empty end,
    if .stretch_median>=$limit.median or .stretch_p95>=$limit.p95 or .stretch_max>=$limit.peak
      then "\($id) mesh stretch" else empty end,
    if .frame_angle_deg_p95>=$limit.angle_deg then "\($id) frame angle" else empty end,
    if .band_id>0 and (.seam_matches-.seam_outliers<8 or .seam_chasm_skipped!=0 or
       .seam_err_um_p95 / $atlas.pitch_um >= $limit.z_p95_px) then "\($id) Z seam" else empty end),
  if ($tiles|length)!=($atlas.sheets|length) or ($tiles|map(.orientation)|unique|length)!=1
    then "Incomplete tiles or inconsistent orientation" else empty end,
  ($tiles | to_entries[] | .key as $id | .value |
    if .status!="NUMERICAL_CHECKS_PASSED" or .support_checked!=true or .physical_acceptance!=false or
       .turn_start!=$atlas.level or .turn_end!=$atlas.turn_end or .ct_pixels[$atlas.offsets_um|index(0)]!=.geometry_pixels
       then "Tile \($id) support or audit" else empty end,
    if .distortion_median>=$limit.median or .distortion_p95>=$limit.p95 or .max_stretch>=1+$limit.peak
       then "Tile \($id) raster distortion" else empty end),
  ($placement.turns[] | select(.pixels==0) | "Missing turn \(.turn)"),
  if ($placement.joins|map(select(.consistent and .from!=null and .to!=null)|.to-.from)|unique|length)!=1
    then "Inconsistent winding direction" else empty end,
  ($placement.joins[] | select(.consistent!=true or .common_rows<2 or .joined_rows!=.common_rows or .duplicate_crossings!=0 or
    .error_px_p95==null or .error_px_p95>=$limit.join_p95_px or .error_px_max>=$limit.peak) |
    "Check turn boundary \(.pair)")
] as $problems |
{schema:"sprezzatura-joint-quality-v1",status:(if ($problems|length)==0 then "NUMERICAL_CHECKS_PASSED" else "REVIEW_REQUIRED" end),
 physical_acceptance:false,physical_review:"unassessed",limits:$limit,issues:$problems,turns:$placement.turns,
 cut:$placement.cut,joins:$placement.joins,bands:$bands,extraction:.joint_checks,zero_layer_round_trip:$placement.zero_layer_round_trip,
 tiles:[$tiles[]|{status,geometry_pixels,unobserved_vertices,unobserved_centers,projection_violations,
    outside_interval,continuity_violations,isolated_pixels,distorted_triangles,
    distortion_median,distortion_p95,max_stretch,max_error_sheets}]}
+ (if $placement.hybrid then {hybrid:$placement.hybrid} else {} end)
+ (if $placement.material then {material:$placement.material} else {} end)
+ (if $placement.tracking then {tracking:$placement.tracking} else {} end)
