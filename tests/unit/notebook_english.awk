# ASD-STE100 checks for Markdown and Bash comments.
function fail(reason) {
    print file ":" NR ": " reason ": " $0 > "/dev/stderr"
    bad=1
}
function flush() {
    if (paragraph>6) fail("more than six sentences in paragraph")
    paragraph=0
}
{
    s=$0
    sub(/^[[:space:]]+/,"",s)
    if (s ~ /^(~~~|```)/) {flush(); fence=!fence; next}
    if (fence) next
    if (s ~ /^(#|\||---|\[!\[|$)/) {
        flush()
        if (s !~ /^[#|]/) next
    }
    heading=(s ~ /^[#|]/)
    proc=(s ~ /^[0-9]+\. +/)
    bullet=(s ~ /^[-*>] +/)
    if(proc || bullet) flush()
    if(tolower(s) ~ /^>? *\*\*note:\*\* *(do not|never|run|set|select|check|use|inspect|open|verify|confirm|enter|click|compare|remove|create|must)/)
        fail("imperative NOTE")
    sub(/^([0-9]+\.|[-*>]) +/,"",s)
    gsub(/\]\([^)]*\)/,"]",s)
    gsub(/`[^`]*`|\$[^$]*\$/," ",s)
    if(comment) gsub(/https?:\/\/[^[:space:]]+/," ",s)
    if(!heading && s ~ /;/) fail("semicolon")
    lower=" " tolower(s) " "
    if(lower ~ /[^a-z0-9_](as appropriate|whenever possible|if necessary|try to|make sure|ensure|utilize|leverage|orchestrate|prior to|subsequent to|in order to|properly|correctly|efficiently|quickly|instantly|cleanly|gracefully|seamlessly|easily|simply|reasonable|scalable|optimized|best practices|user-friendly|high performance|sufficient|adequate|seamless|production-ready|deep dive|super|and\/or|via|cf|vs|etc)[^a-z0-9_]|[^a-z0-9_](e\.g\.|i\.e\.)/)
        fail("unapproved term")
    if(lower ~ /[^a-z0-9_]((don|doesn|didn|isn|aren|wasn|weren|can|couldn|won|wouldn|shouldn|haven|hasn|hadn)'t|(it|that|there|here|what|let)'s|(you|we|they)'(ll|re))[^a-z0-9_]/)
        fail("contraction")
    if(heading) next
    n=split(s,sent,/[.!?][[:space:]]+/)
    for(i=1;i<=n;i++) {
        if(sent[i] !~ /[^[:space:]]/) continue
        count=0
        m=split(sent[i],words,/[[:space:]]+/)
        for(j=1;j<=m;j++) if(words[j] ~ /[a-zA-Z0-9]/) count++
        if(count>(proc ? 20 : 25)) fail("sentence too long")
    }
    if(!proc && !bullet && !comment) paragraph+=n-(s !~ /[.!?] *$/)
}
END {flush();exit bad}
