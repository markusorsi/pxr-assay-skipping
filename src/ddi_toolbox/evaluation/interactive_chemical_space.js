// Small extension to TMAP2's native viewer. Only coarse raster layers enter here.
const densityLayers = __DENSITY_LAYERS__;
const densityBounds = __DENSITY_BOUNDS__;
const densityCanvas = document.createElement('canvas');
densityCanvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:3;opacity:0.65';
document.body.appendChild(densityCanvas);
const densityContext = densityCanvas.getContext('2d');
const densityEnabled = new Set(densityLayers.map((_, index) => index));
const densitySection = document.createElement('section');
densitySection.style.cssText = 'margin-bottom:20px;padding-bottom:12px;border-bottom:1px solid #aaa';
const densityTitle = document.createElement('h3');
densityTitle.textContent = 'Assay collection density';
densityTitle.style.cssText = 'font-size:14px;margin:0 0 10px';
const densityEndpoint = document.createElement('select');
densityEndpoint.setAttribute('aria-label', 'Density endpoint');
for (const name of ['PXR activation', 'CYP3A4 induction']) {
  const option = document.createElement('option');
  option.textContent = name;
  densityEndpoint.appendChild(option);
}
const densityControls = document.createElement('div');
const densityNote = document.createElement('p');
densityNote.style.cssText = 'font-size:12px;line-height:1.5';
densityNote.textContent = 'Only DrugBank structures are selectable. Confidential collections are shown as aggregate density. Intensities are relative within each layer; sparse regions are suppressed. Public-point filters do not change these overlays.';
const densityDetails = document.createElement('details');
densityDetails.style.cssText = 'font-size:12px;line-height:1.5';
const densitySummary = document.createElement('summary');
densitySummary.textContent = 'Map interpretation and data sources';
const densityDescription = document.createElement('p');
densityDescription.textContent = 'Layout shared with the manuscript figure. No confidential structures, identifiers, measurements, individual positions or membership flags are embedded. Only tree edges joining public points are retained. Raster densities use a 24 × 24 grid, suppress cells below five compounds before smoothing, and use four nonzero opacity levels. Raster layers are padded and softened for display. Suppression can make occupied regions appear empty. This is a descriptive visualization, not a formal privacy guarantee. Cohorts use registration dates, not assay dates. Full collections include calibration compounds and training overlaps. DrugBank structures supply chemical context, not confidential assay membership or activity. The HTML requires internet access for TMAP2 rendering dependencies.';
const densitySource = document.createElement('a');
densitySource.textContent = 'DrugBank open structures (CC BY-NC 4.0)';
densitySource.href = 'https://go.drugbank.com/releases/latest#structures';
densitySource.target = '_blank';
densitySource.rel = 'noopener noreferrer';
densityDetails.append(densitySummary, densityDescription, densitySource);
densitySection.append(densityTitle, densityEndpoint, densityControls, densityNote, densityDetails);
exploreBody.prepend(densitySection);
// Pad and soften the published rasters for display without adding compound data.
const densityPadding = 3;
const densityRenderScale = 16;
const densityTextures = [];
densityLayers.forEach((layer, index) => {
  const image = new Image();
  image.onload = () => {
    const texture = document.createElement('canvas');
    texture.width = (image.width + 2 * densityPadding) * densityRenderScale;
    texture.height = (image.height + 2 * densityPadding) * densityRenderScale;
    const context = texture.getContext('2d');
    context.filter = 'blur(' + (0.6 * densityRenderScale) + 'px)';
    context.drawImage(image, densityPadding * densityRenderScale,
      densityPadding * densityRenderScale,
      image.width * densityRenderScale, image.height * densityRenderScale);
    densityTextures[index] = {
      canvas: texture,
      paddingX: densityPadding / image.width,
      paddingY: densityPadding / image.height,
    };
    drawDensity();
  };
  image.src = layer.image;
});
function drawDensity() {
  const ratio = window.devicePixelRatio || 1;
  const width = window.innerWidth, height = window.innerHeight;
  if (densityCanvas.width !== Math.round(width * ratio) || densityCanvas.height !== Math.round(height * ratio)) {
    densityCanvas.width = Math.round(width * ratio);
    densityCanvas.height = Math.round(height * ratio);
  }
  densityContext.setTransform(ratio, 0, 0, ratio, 0, 0);
  densityContext.clearRect(0, 0, width, height);
  const left = edgeXScale(densityBounds[0]), right = edgeXScale(densityBounds[2]);
  const top = edgeYScale(densityBounds[3]), bottom = edgeYScale(densityBounds[1]);
  densityLayers.forEach((layer, index) => {
    const texture = densityTextures[index];
    if (layer.endpoint === densityEndpoint.value && densityEnabled.has(index) && texture) {
      const width = right - left, height = bottom - top;
      const padX = width * texture.paddingX, padY = height * texture.paddingY;
      densityContext.drawImage(texture.canvas, left - padX, top - padY,
        width + 2 * padX, height + 2 * padY);
    }
  });
}
function updateDensityControls() {
  densityControls.replaceChildren();
  densityLayers.forEach((layer, index) => {
    if (layer.endpoint !== densityEndpoint.value) return;
    const label = document.createElement('label'), input = document.createElement('input');
    const swatch = document.createElement('span');
    label.style.cssText = 'display:flex;align-items:center;gap:8px;margin:8px 0';
    input.type = 'checkbox';
    input.checked = densityEnabled.has(index);
    input.onchange = () => {
      if (input.checked) densityEnabled.add(index); else densityEnabled.delete(index);
      drawDensity();
    };
    swatch.style.cssText = 'display:inline-block;width:12px;height:12px;border-radius:50%;background:' + layer.color;
    label.append(input, swatch, document.createTextNode(layer.name));
    densityControls.appendChild(label);
  });
  drawDensity();
}
densityEndpoint.onchange = updateDensityControls;
scatterplot.subscribe('drawing', drawDensity);
window.addEventListener('resize', drawDensity);
updateDensityControls();
togglePanel('explore');
