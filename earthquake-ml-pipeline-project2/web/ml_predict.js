// ml_predict.js - runs the trained scikit-learn pipeline in the browser.
//
// The Python side (ml.py) saves the fitted parameters of the pipeline to
// data/ml_model.json (exported by export_model.py). The pipeline was:
//
//   ColumnTransformer(
//     "num": median-impute depth/lat/lon, then StandardScaler,
//     "cat": OneHotEncoder on region (rare regions share one bucket)
//   )
//   -> RandomForestRegressor (100 trees, averaged)
//
// Both steps are simple math, so this file replays them in JavaScript:
// fill gaps with the medians, scale the numbers, switch on the right region
// column, then walk every tree and average the leaf values. The result is the
// same number the Python model would give - the verification script compares
// hundreds of rows to be sure.
//
// Works in the browser (defines window.EQML) and in Node (module.exports) so
// the verification script can test the exact same code the site uses.
(function (root) {
  "use strict";

  const MEDIAN = Symbol("median");

  // Build a predictor from the parsed JSON of ml_model.json.
  function buildPredictor(model) {
    const meta = model.meta;
    const median = meta.imputer_median;   // one median per numeric column
    const mean = meta.scaler_mean;        // StandardScaler parameters
    const scale = meta.scaler_scale;
    const regionMap = model.region_map;   // region name -> column inside the region block
    const nNum = median.length;           // 3 numeric columns come first
    const nCols = meta.n_output_features; // total width of the model input vector
    const trees = model.trees;

    // Turn one earthquake into the vector the forest expects.
    // sklearn casts the finished vector to float32 before the trees use it
    // (DTYPE in _validate_X_predict), so we fround to stay bit-compatible.
    function toVector(depth, lat, lon, region) {
      const raw = [depth, lat, lon];
      const x = new Float64Array(nCols);
      for (let i = 0; i < nNum; i++) {
        let v = raw[i];
        if (v == null || typeof v !== "number" || Number.isNaN(v)) v = median[i]; // imputer
        x[i] = Math.fround((v - mean[i]) / scale[i]);                             // scaler + float32 cast
      }
      // One-hot: a column per common region, one shared bucket for rare ones.
      // Regions the model has never seen switch nothing on (handle_unknown="ignore").
      const col = regionMap[region];
      if (col != null && nNum + col < nCols) x[nNum + col] = 1;
      return x;
    }

    // Walk one tree: at each split go left when value <= threshold (same rule
    // sklearn uses) until a leaf, then return the leaf's average magnitude.
    // sklearn marks leaves with feature = -2, so any negative feature is a leaf.
    function treePredict(t, x) {
      let node = 0;
      while (t.f[node] >= 0) {
        node = x[t.f[node]] <= t.t[node] ? t.l[node] : t.r[node];
      }
      return t.v[node];
    }

    // Full pipeline for one earthquake. Returns the raw forest average.
    function predictRaw(depth, lat, lon, region) {
      const x = toVector(depth, lat, lon, region);
      let sum = 0;
      for (let i = 0; i < trees.length; i++) sum += treePredict(trees[i], x);
      return sum / trees.length;
    }

    // Same but rounded and clamped to a sensible magnitude range.
    function predict(depth, lat, lon, region) {
      const p = predictRaw(depth, lat, lon, region);
      return Math.round(Math.max(0, p) * 100) / 100;
    }

    return { predict, predictRaw, meta, regionMap, importances: model.importances, evalSample: model.eval_sample };
  }

  // Fetch + parse the model file, then build the predictor. Cached so the page
  // only downloads it once per session.
  let cache = null;
  function load(url) {
    if (!cache) {
      cache = fetch(url)
        .then((r) => {
          if (!r.ok) throw new Error("model file answered " + r.status);
          return r.json();
        })
        .then(buildPredictor);
    }
    return cache;
  }

  const EQML = { buildPredictor, load };
  root.EQML = EQML;
  if (typeof module !== "undefined" && module.exports) module.exports = EQML;
})(typeof window !== "undefined" ? window : globalThis);
