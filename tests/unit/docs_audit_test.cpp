#include "docs_audit.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using docs::Errors;

namespace {
void expect(const Errors& actual, const Errors& expected, const std::string& context) {
    if (actual == expected) return;
    std::cerr << context << '\n';
    for (const auto& error : actual) std::cerr << "got: " << error << '\n';
    for (const auto& error : expected) std::cerr << "expected: " << error << '\n';
    throw std::runtime_error("unexpected audit result");
}

void test_commands() {
    auto check = [](const std::string& line, const Errors& errors) {
        expect(docs::examples("```sh\n" + line + "\n```"), errors, line);
    };
    check("sprezzatura demo --output out", {});
    check("sprezzatura atlas --output bad", {"unknown command: sprezzatura atlas --output bad"});
    check("\"$exe\" scroll missing", {"unknown command: \"$exe\" scroll missing"});
    check("build/cpp/sprezzatura demo \\\n  --removed value", {"demo: unknown option --removed"});
    check("python3.12 tools/missing.py", {"missing script tools/missing.py"});
    check("python -I python/sprezzatura/tests/missing.py", {"missing script python/sprezzatura/tests/missing.py"});
    check("sprezzatura-ai run", {"sprezzatura-ai", "unknown executable sprezzatura-ai"});
    check("bin/sprezzatura-obsolete run", {"unknown executable sprezzatura-obsolete"});
    check("providers/pytorch/smoke.py", {"providers/pytorch/smoke.py"});
    check("ENV='a b' \"$exe\" scroll run --output='a # b' # --removed", {});
    check("sprezzatura scroll run --invalid=1", {"scroll run: unknown option --invalid=1"});
    check("sprezzatura demo --output a\\ b && echo --invalid", {});
    check("sprezzatura demo '", {"sprezzatura demo ': No closing quotation"});
    check("sprezzatura --help\nsprezzatura mcp --stdio\nsprezzatura-sdk demo", {});
    check("exe=build/sprezzatura-native\n\"$exe\" other", {});
    check("bash ./tests/missing.sh", {"missing script ./tests/missing.sh"});
    expect(docs::examples("```python\nsprezzatura bad\n```\n## Historical procedure\n"
                          "```sh\nsprezzatura bad\n```"), {}, "non-shell and historical examples");
}

void test_retired_provider() {
    expect(docs::examples("The bundled PyTorch script hashes its interpreter."),
           {"bundled PyTorch script"}, "retired script");
    expect(docs::examples("Both workers keep a node with a weak normal."),
           {"Both workers keep a node with a weak normal"}, "weak normal");
    expect(docs::examples("The former Python provider is retired."), {}, "current guidance");
    expect(docs::examples("## Historical procedure\nBundled\nPyTorch provider"),
           {"Bundled\nPyTorch provider"}, "retired provider in historical text");
}

void test_site() {
    char directory[] = "build/docs-audit-test-XXXXXX";
    if (!mkdtemp(directory)) throw std::runtime_error("cannot create test site");
    const fs::path root = directory;
    const auto page = root / "index.html";
    expect(docs::site(root), {"missing site index"}, "empty site");
    std::ofstream(page) << R"(<a href="next/#ok">Next</a><a href="/sprezzatura/next/">Home</a>)";
    expect(docs::site(root), {"index.html: missing /sprezzatura/next/", "index.html: missing next/#ok"},
           "missing page");
    fs::create_directory(root / "next");
    const auto target = root / "next/index.html";
    std::ofstream(target) << R"(<h2 id="other">Heading</h2>)";
    expect(docs::site(root), {"index.html: unknown anchor next/#ok"}, "wrong anchor");
    std::ofstream(target) << R"(<h2 id="ok">Heading</h2>)";
    expect(docs::site(root), {}, "valid page");
    fs::create_directory(root / "reference");
    std::ofstream(root / "reference/index.html") << "<a href='ignore.html'>API</a>";
    std::ofstream(page) << R"(<!-- <img src='ignored'> --><a href='reference/#opaque'>API</a>
        <script>let s = "<img src='ignored'>";</script>
        <a href='https://example.org'>Web</a><a href='//example.org'>Web</a>
        <a id="a&amp;b" href="#a%26b">Here</a><A HREF="ne%78t/?q=x#%6fk">Next</A>
        <img src='missing.png'><a href='../../README.md'>Outside</a>)";
    expect(docs::site(root), {"index.html: missing ../../README.md", "index.html: missing missing.png"},
           "local links, images and site boundary");
    fs::remove_all(root);
}

void test_markdown_links() {
    char directory[] = "build/docs-links-test-XXXXXX";
    if (!mkdtemp(directory)) throw std::runtime_error("cannot create test dir");
    const fs::path root = directory;
    fs::create_directories(root / "docs/guides");
    fs::create_directories(root / "records");
    std::ofstream(root / "docs/guides/ok.md") << "# Ok\n";
    const std::string md = R"(
[valid](../docs/guides/ok.md#sec)
[broken](../docs/guides/missing.md)
[escape](../../outside.md)
[web](https://example.org/missing)
[proto](//example.org/missing)
[frag](#local-anchor)
`[inline](../docs/guides/missing.md)`

    [indented](../docs/guides/missing.md)

```md
[fenced](../docs/guides/missing.md)
```
)";
    expect(docs::markdown_links(root / "records/status-history.md", md, root),
           {"broken link ../docs/guides/missing.md", "broken link ../../outside.md"},
           "relative markdown link validation");
    fs::remove_all(root);
}
}  // namespace

int main() try {
    test_commands();
    test_retired_provider();
    test_site();
    test_markdown_links();
    expect(docs::sources(), {}, "current guides");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
