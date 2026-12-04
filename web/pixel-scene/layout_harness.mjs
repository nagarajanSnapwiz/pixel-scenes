// Loads the pure layout code of the real renderer (scene_render.js, shared with index.html and simple.html) so Node can run the real
// solver against the built-in fallback sprites (no live sprite resolver is installed here). Used by test_compiler.mjs.
import * as R from './scene_render.js';

export function loadLayout() {
  const api = { ...R };
  const settings = { sMin: 0.65, sMax: 1.25, maxClamp: 3, integerClamp: true, hierarchyScaleCoupling: true, smartAlphaContact: true, repulsion: true };
  api.layout = (spec, over = {}) => {
    const bands = api.resolveBandGeometry(spec.bands);
    return api.solveSceneLayout(spec, bands, { ...settings, ...over }, 'm-p1');
  };
  return api;
}
