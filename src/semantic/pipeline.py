from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .data.loader import load_temperature_groups
from .representations import build_representation
from .cache.metadata import save_metadata
from .metrics.two_nn import fit_two_nn_from_neighbors
from .fss.collapse import perform_data_collapse
from .fss.tstar import plot_Tstar_multimodel
from .fss.fitting import plot_fit_subplots_from_fitdata
from .plotting.intrinsic_dimension import plot_id_vs_temperature
from .metrics.local_pca import compute_local_pca_dimension
from .plotting.local_pca import plot_local_pca_vs_temp
from .metrics.knn_mle import compute_knn_mle_dimension
from .plotting.knn_mle import plot_knn_mle_fit_subplots

def _tag(t):
    return f"{float(t):.12g}".replace("-","m").replace(".","p")

def _json_serializable(obj):
    if isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_serializable(v) for v in obj]
    return obj

class FSSPipeline:
    def __init__(self,cfg):
        self.cfg=cfg
        self.representation=None

    def _experiment_dir(self):
        explicit=self.cfg.get("output",{}).get("dir")
        if explicit:
            p=Path(explicit)
        else:
            name=self.cfg.get("experiment",{}).get("name","experiment")
            p=Path(self.cfg.get("project",{}).get("output_dir","outputs"))/name
        p.mkdir(parents=True,exist_ok=True)
        return p

    def _common_ensemble(self,groups):
        if not self.cfg["fss"].get("common_ensemble",False):
            return groups
        max_L=max(map(int,self.cfg["fss"]["sizes"]))
        tok=self.representation.tokenizer
        out={}
        for T,texts in groups.items():
            kept=[]
            for text in texts:
                ids=tok(text,add_special_tokens=True,truncation=False)["input_ids"]
                if len(ids)>=max_L: kept.append(text)
            print(f"[common ensemble] T={T:g}: {len(kept)}/{len(texts)} texts >= {max_L} tokens")
            out[T]=kept
        return out

    def run(self):
        data_path=self.cfg["experiment"]["input"]
        outdir=self._experiment_dir()
        save_metadata(outdir/"metadata.json",self.cfg)

        groups=load_temperature_groups(data_path)
        self.representation=build_representation(self.cfg)
        groups=self._common_ensemble(groups)

        fss=self.cfg["fss"]
        sizes=[int(x) for x in fss["sizes"]]
        mu_cutoff=fss.get("mu_cutoff",0.2)
        lo,hi=fss.get("temperature_range",[-np.inf,np.inf])
        
        # 读取指标计算开关
        metrics_to_run = self.cfg.get("metrics_to_run", ["two_nn", "knn_mle", "local_pca"])
        print(f"[config] metrics_to_run: {metrics_to_run}", flush=True)

        knn_cfg=self.cfg.get("knn_mle",{}) or {}
        knn_k_min=int(knn_cfg.get("k_min",2))
        knn_k_max=int(knn_cfg.get("k_max",32))
        knn_boot=int(knn_cfg.get("n_bootstrap",100))
        knn_seed=int(knn_cfg.get("seed",0))
        knn_max_points=knn_cfg.get("max_points",None)
        
        fss_estimator=fss.get("id_estimator","two_nn")
        
        # 读取分箱、多项式阶数、锁定 Tc 等开关
        bin_size = int(fss.get("bin_size", 1))
        poly_degrees = fss.get("poly_degrees", [5, 6, 7, 8])
        fix_Tc = fss.get("fix_Tc", None)
        if fix_Tc is not None:
            fix_Tc = float(fix_Tc)
            print(f"[config] ⚠️ 锁定 Tc = {fix_Tc}", flush=True)

        outcomes={}
        fits={}
        diagnostics={}
        lpca_outcomes = {} 
        knn_outcomes = {}  
        knn_fits = {}      
        knn_diagnostics = {}  

        neighbor_dir=outdir/"neighbors"
        neighbor_dir.mkdir(parents=True,exist_ok=True)
        metrics_cache_dir = outdir / "metrics_cache"
        metrics_cache_dir.mkdir(parents=True, exist_ok=True)
        force_recompute = self.cfg.get("force_recompute", False)

        for L in sizes:
            ts=[]; ids=[]; stds=[]; fit_list=[]
            diagnostics[L]={}
            lp_ts=[]; lp_means=[]; lp_stds=[]; lp_dists={}
            knn_ts=[]; knn_ids=[]; knn_stds=[]; knn_fit_list=[]
            knn_diagnostics[L]={}

            for T in sorted(groups):
                if not (lo<=T<=hi):
                    continue
                
                metric_cache_file = metrics_cache_dir / f"metrics_L{L}_T{_tag(T)}.json"
                
                if metric_cache_file.exists() and not force_recompute:
                    try:
                        cached = json.loads(metric_cache_file.read_text())
                        print(f"[Cache Hit] T={T:g}, L={L}: Loading from disk...", flush=True)
                        
                        # 读取缓存时严格检查 metrics_to_run 开关
                        if "two_nn" in metrics_to_run and cached.get("id_2nn") is not None:
                            ts.append(cached["T"]); ids.append(cached["id_2nn"]); stds.append(cached["std_2nn"])
                            fit_list.append((cached["T"], cached["id_2nn"], np.array(cached["fit_x"]), np.array(cached["fit_y"])))
                            diagnostics[L][str(T)] = cached["diag_2nn"]
                            
                        if "local_pca" in metrics_to_run and cached.get("lpca_mean") is not None:
                            lp_ts.append(cached["T"]); lp_means.append(cached["lpca_mean"]); lp_stds.append(cached["lpca_std"])
                            lp_dists[str(T)] = cached["lpca_dims"]
                            
                        if "knn_mle" in metrics_to_run and cached.get("knn_id") is not None:
                            knn_ts.append(cached["T"]); knn_ids.append(cached["knn_id"]); knn_stds.append(cached["knn_std"])
                            knn_fit_list.append((cached["T"], cached["knn_id"], cached["knn_ks"], cached["knn_d_by_k"]))
                            knn_diagnostics[L][str(T)] = cached["knn_diag"]
                            
                        continue 
                    except Exception as e:
                        print(f"[Cache Error] Failed to load {metric_cache_file}: {e}. Recomputing...", flush=True)

                texts=groups[T]
                cache=neighbor_dir/f"{self.cfg['representation']['type']}_T{_tag(T)}_L{L}.npz"

                vecs=None
                if "local_pca" in metrics_to_run or "knn_mle" in metrics_to_run:
                    try:
                        vecs=self.representation.get_vectors(texts,L)
                    except Exception as e:
                        print(f"[vectors skip] T={T:g}, L={L}: {e}", flush=True)

                current_metrics = {"T": float(T), 
                                   "id_2nn": None, "std_2nn": None, "fit_x": None, "fit_y": None, "diag_2nn": None,
                                   "lpca_mean": None, "lpca_std": None, "lpca_dims": None,
                                   "knn_id": None, "knn_std": None, "knn_ks": None, "knn_d_by_k": None, "knn_diag": None}

                if "local_pca" in metrics_to_run and vecs is not None:
                    try:
                        lp_mean, lp_std, lp_dims = compute_local_pca_dimension(vecs, k_neighbors=20, var_threshold=0.90)
                        lp_ts.append(float(T)); lp_means.append(lp_mean); lp_stds.append(lp_std); lp_dists[str(T)] = lp_dims
                        print(f"[Local PCA] T={T:g}, L={L}: ID={lp_mean:.2f} ± {lp_std:.2f}", flush=True)
                        current_metrics.update({"lpca_mean": lp_mean, "lpca_std": lp_std, "lpca_dims": lp_dims})
                    except Exception as e:
                        print(f"[Local PCA skip] T={T:g}, L={L}: {e}", flush=True)

                if "two_nn" in metrics_to_run:
                    try:
                        r1,r2=self.representation.compute_neighbors(texts,L,cache)
                        slope,std,x,y,diag=fit_two_nn_from_neighbors(r1,r2,mu_cutoff=mu_cutoff,return_fit_data=True)
                        print(f"[ID] T={T:g}, L={L}: d={slope:.6f} ± {std:.6f}, Nfit={diag['n_fit']}, zero-r1={diag['zero_r1']}")
                        ts.append(float(T)); ids.append(slope); stds.append(std)
                        fit_list.append((float(T),slope,x.copy(),y.copy()))
                        diagnostics[L][str(T)]=diag
                        current_metrics.update({"id_2nn": slope, "std_2nn": std, "fit_x": x.tolist(), "fit_y": y.tolist(), "diag_2nn": diag})
                    except ValueError as e:
                        print(f"[skip 2NN] T={T:g}, L={L}: {e}")

                if "knn_mle" in metrics_to_run and vecs is not None:
                    try:
                        knn_cache=neighbor_dir/f"knn_mle_T{_tag(T)}_L{L}.npz"
                        d_hat,d_std,ks,d_by_k,diag=compute_knn_mle_dimension(
                            vecs,k_min=knn_k_min,k_max=knn_k_max,
                            n_bootstrap=knn_boot,seed=knn_seed,
                            max_points=knn_max_points,
                            cache_path=knn_cache,return_fit_data=True
                        )
                        print(f"[kNN-MLE] T={T:g}, L={L}: d={d_hat:.4f} ± {d_std:.4f}, "
                              f"zero-dist={diag['n_zero']}, N={diag['n_points']}", flush=True)
                        knn_ts.append(float(T)); knn_ids.append(d_hat); knn_stds.append(d_std)
                        knn_fit_list.append((float(T),d_hat,list(ks),list(d_by_k)))
                        knn_diagnostics[L][str(T)]=diag
                        current_metrics.update({"knn_id": d_hat, "knn_std": d_std, "knn_ks": list(ks), "knn_d_by_k": list(d_by_k), "knn_diag": diag})
                    except ValueError as e:
                        print(f"[skip kNN-MLE] T={T:g}, L={L}: {e}", flush=True)

                if current_metrics["id_2nn"] is not None or current_metrics["knn_id"] is not None or current_metrics["lpca_mean"] is not None:
                    try:
                        metric_cache_file.write_text(json.dumps(_json_serializable(current_metrics), indent=2), encoding="utf-8")
                    except Exception as e:
                        print(f"[Cache Write Error] Could not save {metric_cache_file}: {e}", flush=True)

            if ts:
                idx = np.argsort(ts)
                outcomes[L]={"temps":[ts[i] for i in idx],"ids":[ids[i] for i in idx],"stds":[stds[i] for i in idx]}
                fit_list.sort(key=lambda z:z[0]); fits[L]=fit_list

            if lp_ts:
                idx = np.argsort(lp_ts)
                lpca_outcomes[L] = {
                    "temps": [lp_ts[i] for i in idx],
                    "means": [lp_means[i] for i in idx],
                    "stds": [lp_stds[i] for i in idx]
                }
                (outdir/f"local_pca_L{L}.json").write_text(json.dumps(lpca_outcomes[L], indent=2))
                (outdir/f"local_pca_dists_L{L}.json").write_text(json.dumps(lp_dists, indent=2))

            if knn_ts:
                idx = np.argsort(knn_ts)
                knn_outcomes[L]={"temps":[knn_ts[i] for i in idx],
                                 "ids":[knn_ids[i] for i in idx],
                                 "stds":[knn_stds[i] for i in idx]}
                knn_fit_list.sort(key=lambda z:z[0]); knn_fits[L]=knn_fit_list

        # 严格根据开关，只保存被选中的指标并画图
        if "two_nn" in metrics_to_run and outcomes:
            (outdir/"intrinsic_dimension.json").write_text(json.dumps(outcomes,indent=2),encoding="utf-8")
            (outdir/"two_nn_diagnostics.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
            plot_id_vs_temperature(outcomes,outdir/"id_vs_temperature.pdf","L")
            print("[plot] Saved Two-NN plots.")

        if "local_pca" in metrics_to_run and lpca_outcomes:
            plot_local_pca_vs_temp(lpca_outcomes, outdir/"local_pca_vs_temperature.pdf")
            print("[plot] Saved Local PCA plots.")

        if "knn_mle" in metrics_to_run and knn_outcomes:
            (outdir/"intrinsic_dimension_knn_mle.json").write_text(
                json.dumps(knn_outcomes,indent=2),encoding="utf-8")
            (outdir/"knn_mle_diagnostics.json").write_text(
                json.dumps(knn_diagnostics,indent=2),encoding="utf-8")
            plot_id_vs_temperature(knn_outcomes,
                outdir/"knn_mle_id_vs_temperature.pdf","L")
            plot_knn_mle_fit_subplots(knn_fits,str(outdir),
                model_label=self.cfg["representation"]["type"],size_label="L")
            print("[plot] Saved kNN-MLE plots.")

        has_data = False
        if "two_nn" in metrics_to_run and outcomes: has_data = True
        if "local_pca" in metrics_to_run and lpca_outcomes: has_data = True
        if "knn_mle" in metrics_to_run and knn_outcomes: has_data = True
        if not has_data:
            raise RuntimeError("No valid intrinsic-dimension results for the selected metrics.")

        guess=self.cfg.get("initial_guess",{})
        Tc=guess.get("Tc",fss.get("guess_Tc",1.2))
        nu=guess.get("nu",fss.get("guess_nu",1.0))
        xi=guess.get("xi",fss.get("guess_xi",0.0))

        outcomes_for_fss=None
        if fss_estimator=="knn_mle" and "knn_mle" in metrics_to_run and knn_outcomes:
            outcomes_for_fss=knn_outcomes
            print(f"[FSS] data collapse 使用 knn_mle 的 ID", flush=True)
        elif fss_estimator=="two_nn" and "two_nn" in metrics_to_run and outcomes:
            outcomes_for_fss=outcomes
            print(f"[FSS] data collapse 使用 two_nn 的 ID", flush=True)
        else:
            if outcomes: outcomes_for_fss = outcomes
            elif knn_outcomes: outcomes_for_fss = knn_outcomes
            if outcomes_for_fss is not None:
                print(f"[FSS] 指定的 {fss_estimator} 结果为空，回退到可用数据。", flush=True)

        collapse = None
        if outcomes_for_fss:
            collapse=perform_data_collapse(
                outcomes_for_fss,
                str(outdir/f"collapse_{fss_estimator}.pdf"),
                Tc, nu, xi, 
                poly_degrees=poly_degrees, 
                bin_size=bin_size,
                fix_Tc=fix_Tc
            )

            if collapse and collapse.get("Tc") is not None:
                plot_Tstar_multimodel(outcomes_for_fss,collapse.get("Tc"),collapse.get("nu"),d=2,output_dir=str(outdir))

        if "two_nn" in metrics_to_run and fits:
            plot_fit_subplots_from_fitdata(fits,str(outdir),model_label=self.cfg["representation"]["type"],size_label="L")

        return collapse