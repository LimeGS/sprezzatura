# Wheel metadata uses folded email headers. Ignore the description body.
function check_header(line) {
    if (tolower(line) ~ /^name:/ && (line != "Name: " dist || ++names != 1)) exit 1
    if (tolower(line) ~ /^version:/ && (line != "Version: " version || ++versions != 1)) exit 1
    if (tolower(line) ~ /^requires-dist:[[:space:]]*winding[-_.]+field([-_.]+cli)?([^a-z0-9_.-]|$)/) exit 1
}
{ sub(/\r$/, "") }
!length { body=1 }
body { next }
/\r/ { exit 1 }
/^[ \t]/ { if (!header) exit 1; header = header $0; next }
!/^[[:alnum:]-]+:/ { exit 1 }
{ check_header(header); header = $0 }
END {
    check_header(header)
    if (names != 1 || versions != 1) exit 1
}
