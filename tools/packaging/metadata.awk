# Wheel metadata uses folded email headers. Ignore the description body.
function check_header(line) {
    if (line ~ /^Name: / && (substr(line, 7) != dist || ++names != 1)) exit 1
    if (line ~ /^Version: / && (substr(line, 10) != version || ++versions != 1)) exit 1
    if (tolower(line) ~ /^requires-dist:[[:space:]]*winding[-_.]+field([-_.]+cli)?([^a-z0-9_.-]|$)/) exit 1
}
{ sub(/\r$/, "") }
!length { exit }
/^[ \t]/ { header = header $0; next }
{ check_header(header); header = $0 }
END {
    check_header(header)
    if (names != 1 || versions != 1) exit 1
}
