"""Validation Agent: deterministic computational checks on workflow outputs.

Passing means files are present, loadable, numerically sane and internally consistent. It does NOT
establish biological correctness; marker/label consistency checks are advisory warnings.
"""
from __future__ import annotations

from pathlib import Path

from ...schemas import ValidationCheck, ValidationInput, ValidationReport
from ...tools.panels import PANELS
from ..base import BaseAgent

MIN_CLUSTER_CELLS = 10
NEG_FRACTION_WARN = 0.5
TOP_MARKERS = 50


class ValidationAgent(BaseAgent[ValidationInput, ValidationReport]):
    name = "validation"
    responsibility = "Check output files, numerical sanity, clustering/marker consistency and label plausibility."
    input_model = ValidationInput
    output_model = ValidationReport

    def execute(self, inp: ValidationInput) -> ValidationReport:
        self.checks: list[ValidationCheck] = []
        self.rd = Path(inp.results_dir).resolve()
        notes = ["Computational validation only: passing does not establish biological correctness.",
                 "Label/marker checks are advisory (warnings), not proof of misannotation."]
        self._outputs(inp)
        self._steps(inp)
        tools = {s.tool: s for s in inp.plan.steps}
        self._metadata()
        ad = self._load(tools)
        if ad is None:
            notes.append("No loadable processed AnnData: content checks were skipped.")
            return ValidationReport(checks=self.checks, notes=notes)
        self._dims(ad, inp)
        self._finite(ad)
        self._embeddings(ad, tools)
        key = self._cluster_key(tools)
        if key:
            self._clusters(ad, key)
        markers = self._markers(ad, tools)
        if "annotate_cell_types" in tools:
            self._annotation(ad, tools["annotate_cell_types"], markers)
        return ValidationReport(checks=self.checks, notes=notes)

    # ---- helpers ---------------------------------------------------------
    def _add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append(ValidationCheck(name=name, status=status, detail=detail))

    def _path(self, rel: str) -> Path | None:
        p = (self.rd / rel).resolve()
        return p if self.rd in p.parents else None   # never read outside the results directory

    # ---- checks ----------------------------------------------------------
    def _outputs(self, inp):
        bad = []
        for rel in inp.expected_outputs:
            p = self._path(rel)
            if p is None or not p.is_file() or p.stat().st_size == 0:
                bad.append(rel)
        self._add("expected_outputs_present", "fail" if bad else "pass",
                  f"missing or empty: {bad}" if bad else f"{len(inp.expected_outputs)} expected files present and non-empty")

    def _steps(self, inp):
        want = [s.id for s in inp.plan.steps]
        got = inp.execution.completed_steps
        self._add("all_plan_steps_completed", "pass" if got == want else "fail",
                  "" if got == want else f"expected {want}, completed {got}")

    def _metadata(self):
        import json
        p = self._path("run_metadata.json")
        try:
            meta = json.loads(p.read_text())
            ok = "seed" in meta and bool(meta.get("packages"))
            self._add("run_metadata", "pass" if ok else "fail", "" if ok else "seed/packages missing")
        except Exception as exc:  # noqa: BLE001
            self._add("run_metadata", "fail", f"unreadable: {exc}")

    def _load(self, tools):
        step = tools.get("save_adata")
        if step is None:
            self._add("processed_object", "warn", "plan has no save_adata step; content checks skipped")
            return None
        fn = {**{"filename": "processed.h5ad"}, **step.parameters}["filename"]
        p = self._path(fn)
        try:
            import anndata
            ad = anndata.read_h5ad(p)
        except Exception as exc:  # noqa: BLE001
            self._add("processed_object_loadable", "fail", f"{type(exc).__name__}: {exc}")
            return None
        self._add("processed_object_loadable", "pass", f"{ad.n_obs} cells x {ad.n_vars} genes")
        return ad

    def _dims(self, ad, inp):
        p = inp.profile
        if ad.n_obs == 0 or ad.n_vars == 0:
            self._add("dimensions", "fail", f"empty object {ad.n_obs}x{ad.n_vars}")
        elif ad.n_obs > p.n_obs or ad.n_vars > p.n_vars:
            self._add("dimensions", "fail", f"object ({ad.n_obs}x{ad.n_vars}) larger than input ({p.n_obs}x{p.n_vars})")
        else:
            kept = ad.n_obs / p.n_obs
            self._add("dimensions", "warn" if kept < 0.5 else "pass",
                      f"cells {p.n_obs}->{ad.n_obs} ({kept:.0%} kept), genes {p.n_vars}->{ad.n_vars}")

    @staticmethod
    def _all_finite(m) -> bool:
        import numpy as np
        data = m.data if hasattr(m, "data") and hasattr(m, "indptr") else np.asarray(m)
        return bool(np.isfinite(data).all())

    def _finite(self, ad):
        bad = [] if self._all_finite(ad.X) else ["X"]
        bad += [f"layers[{k}]" for k, v in ad.layers.items() if not self._all_finite(v)]
        bad += [f"obsm[{k}]" for k, v in ad.obsm.items() if not self._all_finite(v)]
        self._add("finite_values", "fail" if bad else "pass", f"non-finite values in {bad}" if bad else "X, layers and embeddings are finite")

    def _embeddings(self, ad, tools):
        problems = []
        for tool, key, cols in (("pca", "X_pca", None), ("umap", "X_umap", 2)):
            if tool in tools:
                if key not in ad.obsm:
                    problems.append(f"{key} missing")
                elif ad.obsm[key].shape[0] != ad.n_obs or (cols and ad.obsm[key].shape[1] != cols):
                    problems.append(f"{key} has shape {ad.obsm[key].shape}")
        if problems or any(t in tools for t in ("pca", "umap")):
            self._add("embeddings", "fail" if problems else "pass", "; ".join(problems) or "expected embeddings present with correct shape")

    @staticmethod
    def _cluster_key(tools) -> str | None:
        """The cluster column the plan works with: its own leiden step, else the column named by the marker or label step."""
        if "leiden" in tools:
            return "leiden"
        if "annotate_cell_types" in tools:
            return {**{"cluster_key": "leiden"}, **tools["annotate_cell_types"].parameters}["cluster_key"]
        if "rank_genes_groups" in tools:
            return {**{"groupby": "leiden"}, **tools["rank_genes_groups"].parameters}["groupby"]
        return None

    def _clusters(self, ad, key="leiden"):
        if key not in ad.obs:
            self._add("clustering", "fail", f"obs['{key}'] missing")
            return
        sizes = ad.obs[key].value_counts()
        n = len(sizes)
        small = [str(k) for k, v in sizes.items() if v < MIN_CLUSTER_CELLS]
        if n < 2:
            self._add("clustering", "fail", "only one cluster found")
        else:
            self._add("clustering", "warn" if small else "pass",
                      f"{n} clusters; sizes {int(sizes.min())}-{int(sizes.max())}"
                      + (f"; clusters under {MIN_CLUSTER_CELLS} cells: {small} (interpret with caution)" if small else ""))

    def _markers(self, ad, tools):
        step = tools.get("rank_genes_groups")
        if step is None:
            return None
        import pandas as pd
        p = self._path("marker_genes.csv")
        try:
            df = pd.read_csv(p)
        except Exception as exc:  # noqa: BLE001
            self._add("marker_table", "fail", f"unreadable: {exc}")
            return None
        need = {"group", "names", "scores", "pvals_adj", "logfoldchanges"}
        if df.empty or not need <= set(df.columns):
            self._add("marker_table", "fail", f"empty or missing columns {sorted(need - set(df.columns))}")
            return None
        df["group"] = df["group"].astype(str)
        key = {**{"groupby": "leiden"}, **step.parameters}["groupby"]
        groups = set(ad.obs[key].astype(str).unique()) if key in ad.obs else set()
        missing = sorted(groups - set(df["group"]))
        sig = df[(df["pvals_adj"] < 0.05) & (df["logfoldchanges"] > 0)]
        no_sig = sorted(groups - set(sig["group"]))
        status = "fail" if missing else ("warn" if no_sig else "pass")
        self._add("marker_table", status,
                  f"groups without any marker rows: {missing}" if missing else
                  (f"no significant markers (padj<0.05, log2FC>0) for clusters {no_sig}" if no_sig
                   else f"{len(groups)} groups, all with significant markers"))
        return df

    def _annotation(self, ad, step, markers):
        import pandas as pd
        p = self._path("cluster_annotation_candidates.csv")
        try:
            ann = pd.read_csv(p, index_col=0)
            ann.index = ann.index.astype(str)
        except Exception as exc:  # noqa: BLE001
            self._add("annotation_table", "fail", f"unreadable: {exc}")
            return
        params = step.parameters
        key = params.get("cluster_key", "leiden")
        clusters = set(ad.obs[key].astype(str).unique())
        if set(ann.index) != clusters:
            self._add("annotation_table", "fail", f"clusters differ: table {sorted(ann.index)} vs data {sorted(clusters)}")
            return
        unassigned = sorted(ann.index[ann["candidate_label"] == "unassigned"])
        self._add("annotation_table", "warn" if unassigned else "pass",
                  f"{len(ann)} clusters labelled" + (f"; unassigned: {unassigned}" if unassigned else ""))
        panel = params.get("markers") or PANELS.get(params.get("panel"), {})
        issues = []
        source = ad.raw if ad.raw is not None else ad
        names = {str(n).upper(): n for n in source.var_names}
        for cl, row in ann.iterrows():
            spec = panel.get(row["candidate_label"])
            if spec is None:
                continue
            pos, neg = (spec.get("positive", []), spec.get("negative", [])) if isinstance(spec, dict) else (spec, [])
            cells = (ad.obs[key].astype(str) == cl).values
            neg = [names[g.upper()] for g in neg if g.upper() in names]
            if neg:
                x = source[cells, neg].X
                x = x.toarray() if hasattr(x, "toarray") else x
                for g, frac in zip(neg, (x > 0).mean(axis=0)):
                    if frac > NEG_FRACTION_WARN:
                        issues.append(f"cluster {cl} labelled {row['candidate_label']} but {g} detected in {frac:.0%} of its cells")
            if markers is not None and pos:
                sig = markers[(markers["group"] == cl) & (markers["pvals_adj"] < 0.05) & (markers["logfoldchanges"] > 0)]
                top = {str(n).upper() for n in sig.nlargest(TOP_MARKERS, "scores")["names"]}
                if not top & {g.upper() for g in pos}:
                    issues.append(f"cluster {cl} labelled {row['candidate_label']} but none of its panel genes {pos} "
                                  f"are among its top {TOP_MARKERS} markers")
        self._add("label_marker_consistency", "warn" if issues else "pass",
                  "; ".join(issues) if issues else "labels consistent with panel negative genes and top markers")
