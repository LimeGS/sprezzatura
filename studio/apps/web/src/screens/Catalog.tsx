import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Capabilities, Operation, Recipe } from "../api/types";
import { Badge, Button, ErrorNotice, Input, Loading, PageHeader, Panel, Stat, formatDate, stateTone } from "../ui";
import { Link } from "../router";
import { ArrowRight, BookOpen, ChevronDown, Search } from "lucide-react";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../components/ui/table";

export function CatalogScreen() {
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: () => api<Capabilities>("capabilities_v1_capabilities_get"),
  });
  const operations = useQuery({
    queryKey: ["operations"],
    queryFn: () => api<{ operations: Operation[]; contract_digest: string }>("operations_v1_operations_get"),
  });
  const recipes = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api<{ recipes: Recipe[] }>("recipes_v1_recipes_get"),
  });

  const [category, setCategory] = useState("all");
  const [search, setSearch] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);

  const categories = useMemo(() => {
    const counts = new Map<string, number>();
    for (const recipe of recipes.data?.recipes ?? [])
      counts.set(recipe.category, (counts.get(recipe.category) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [recipes.data]);

  const visibleRecipes = useMemo(() => {
    const query = search.trim().toLowerCase();
    return (recipes.data?.recipes ?? []).filter(
      (recipe) =>
        (category === "all" || recipe.category === category) &&
        (!query ||
          recipe.title.toLowerCase().includes(query) ||
          recipe.id.toLowerCase().includes(query) ||
          recipe.operation_id.toLowerCase().includes(query)),
    );
  }, [recipes.data, category, search]);

  if (capabilities.isPending || operations.isPending || recipes.isPending)
    return <Loading label="Reading the frozen contract" />;
  if (capabilities.error) return <ErrorNotice error={capabilities.error} onRetry={() => void capabilities.refetch()} />;
  if (operations.error) return <ErrorNotice error={operations.error} onRetry={() => void operations.refetch()} />;
  if (recipes.error) return <ErrorNotice error={recipes.error} onRetry={() => void recipes.refetch()} />;

  const caps = capabilities.data;

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Gate 0 · catalog"
        title="The frozen contract, made operable"
        description="Every recipe below compiles a real winding-field-cli invocation from the frozen parser. Numerical qualification is reported separately from implementation."
        actions={
          <Button variant="primary" asChild>
            <Link to="/plan">
              Plan a run
              <ArrowRight aria-hidden="true" />
            </Link>
          </Button>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Frozen operations"
          value={`${operations.data.operations.length}`}
          detail={`digest ${caps.contract_digest.slice(0, 12)}…`}
        />
        <Stat
          label="CLI checkout"
          value={<span className="font-mono text-sm">{caps.cli.commit?.slice(0, 10) ?? "unrecorded"}</span>}
          detail={
            !caps.cli.commit ? "No checkout metadata" : caps.cli.dirty ? "dirty worktree (recorded)" : "clean worktree"
          }
          tone={caps.cli.dirty ? "warn" : "neutral"}
        />
        <Stat
          label="Core pin"
          value={!caps.core.pinned_revision ? "unrecorded" : caps.core.matches_pinned_revision ? "matched" : "drifted"}
          detail={caps.core.pinned_revision?.slice(0, 12) ?? "No revision metadata"}
          tone={!caps.core.pinned_revision ? "neutral" : caps.core.matches_pinned_revision ? "good" : "bad"}
        />
        <Stat
          label="Accelerators"
          value={
            <span className="flex flex-wrap gap-1">
              {(["cpu", "cuda", "mps"] as const).map((name) => (
                <Badge key={name} tone={caps.accelerators[name]?.available ? "good" : "neutral"}>
                  {name} {caps.accelerators[name]?.available ? "works" : "unavailable"}
                </Badge>
              ))}
            </span>
          }
        />
      </div>

      <Panel
        title={
          <span className="flex items-center gap-2">
            <BookOpen className="size-5 text-muted-foreground" aria-hidden="true" />
            Recipes · {visibleRecipes.length}
          </span>
        }
        actions={
          <div className="relative w-full sm:w-72">
            <Search
              className="pointer-events-none absolute left-3 top-3 size-4 text-muted-foreground"
              aria-hidden="true"
            />
            <Input
              aria-label="Search recipes"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Filter recipes, ids, operations"
              className="pl-9"
            />
          </div>
        }
      >
        <div className="mb-4 flex flex-wrap gap-1.5">
          <Button
            size="sm"
            variant={category === "all" ? "primary" : "subtle"}
            aria-pressed={category === "all"}
            onClick={() => setCategory("all")}
          >
            all · {recipes.data.recipes.length}
          </Button>
          {categories.map(([name, count]) => (
            <Button
              size="sm"
              variant={category === name ? "primary" : "subtle"}
              aria-pressed={category === name}
              key={name}
              onClick={() => setCategory(name)}
            >
              {name} · {count}
            </Button>
          ))}
        </div>

        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {visibleRecipes.map((recipe) => (
            <article
              key={recipe.id}
              className="flex min-w-0 flex-col rounded-lg border border-border bg-background/40 p-5 transition-colors hover:border-stone-500"
            >
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-sm font-semibold leading-5 text-stone-100">{recipe.title}</h3>
                <Badge tone="neutral">{recipe.category}</Badge>
              </div>
              <p className="mt-2 break-all font-mono text-xs text-muted-foreground">{recipe.id}</p>
              <p className="mt-3 flex-1 text-sm leading-6 text-muted-foreground">{recipe.description}</p>
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <Badge tone="info">{recipe.operation_id}</Badge>
                <Badge tone={stateTone(recipe.runtime_requirements.runtime_profile?.toUpperCase())}>
                  {recipe.runtime_requirements.runtime_profile ?? "runtime n/a"}
                </Badge>
                <Badge tone="neutral">{recipe.terminal}</Badge>
              </div>
              <div className="mt-3 flex items-center justify-between border-t border-white/[0.06] pt-3">
                <Link
                  to={`/plan?recipe=${encodeURIComponent(recipe.id)}`}
                  className="inline-flex items-center gap-2 text-sm font-medium text-stone-100 hover:underline"
                >
                  Plan this recipe <ArrowRight className="size-4" aria-hidden="true" />
                </Link>
                {recipe.notes.length ? (
                  <span className="text-xs text-muted-foreground">{recipe.notes.length} note(s)</span>
                ) : null}
              </div>
            </article>
          ))}
        </div>
        {!visibleRecipes.length ? (
          <p className="py-6 text-center text-sm text-muted-foreground">No recipe matches this filter.</p>
        ) : null}
      </Panel>

      <Panel title={`Frozen operations · ${operations.data.operations.length}`}>
        <div className="overflow-x-auto">
          <Table aria-label="Frozen operations">
            <TableHeader>
              <TableRow>
                <TableHead>Operation</TableHead>
                <TableHead>CLI path</TableHead>
                <TableHead>Class</TableHead>
                <TableHead>Parameters</TableHead>
                <TableHead>Source</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {operations.data.operations.map((operation) => {
                const required = Object.values(operation.parameters).filter((parameter) => parameter.required).length;
                const open = expanded === operation.operation_id;
                return (
                  <FragmentRow
                    key={operation.operation_id}
                    operation={operation}
                    required={required}
                    open={open}
                    onToggle={() => setExpanded(open ? null : operation.operation_id)}
                  />
                );
              })}
            </TableBody>
          </Table>
        </div>
        <p className="mt-4 text-sm leading-6 text-muted-foreground">
          Imported {formatDate(new Date().toISOString())} from the real argparse parsers; every row is compiled and
          preflighted in the contract tests.
        </p>
      </Panel>
    </div>
  );
}

function FragmentRow({
  operation,
  required,
  open,
  onToggle,
}: {
  operation: Operation;
  required: number;
  open: boolean;
  onToggle: () => void;
}) {
  return (
    <>
      <TableRow className="cursor-pointer align-top" onClick={onToggle}>
        <TableCell>
          <Button
            variant="ghost"
            size="sm"
            onClick={(event) => {
              event.stopPropagation();
              onToggle();
            }}
            aria-expanded={open}
            className="h-auto justify-start px-0 py-1 font-mono text-sm text-stone-100"
          >
            <ChevronDown
              className={`size-4 shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
            {operation.operation_id}
          </Button>
        </TableCell>
        <TableCell className="font-mono text-sm text-muted-foreground">{operation.cli_path.join(" ")}</TableCell>
        <TableCell>
          <Badge tone={operation.classification === "user" ? "info" : "neutral"}>{operation.classification}</Badge>
        </TableCell>
        <TableCell className="text-muted-foreground">
          {Object.keys(operation.parameters).length} · {required} required
        </TableCell>
        <TableCell className="min-w-56 whitespace-normal text-muted-foreground">
          {operation.description ?? "—"}
        </TableCell>
      </TableRow>
      {open ? (
        <TableRow className="bg-background/40">
          <TableCell colSpan={5} className="p-4">
            <Table aria-label={`${operation.operation_id} parameters`}>
              <TableHeader>
                <TableRow>
                  <TableHead>Parameter</TableHead>
                  <TableHead>Flag</TableHead>
                  <TableHead>Kind</TableHead>
                  <TableHead>Required</TableHead>
                  <TableHead>Default</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {Object.entries(operation.parameters).map(([name, spec]) => (
                  <TableRow key={name}>
                    <TableCell className="font-mono text-stone-300">{name}</TableCell>
                    <TableCell className="font-mono text-muted-foreground">{spec.flag ?? "positional"}</TableCell>
                    <TableCell className="text-muted-foreground">{spec.value_kind}</TableCell>
                    <TableCell>{spec.required ? "yes" : "no"}</TableCell>
                    <TableCell className="font-mono text-muted-foreground">
                      {spec.default === null ? "—" : JSON.stringify(spec.default)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableCell>
        </TableRow>
      ) : null}
    </>
  );
}
