(function () {
  'use strict';

  /**
   * Utility helpers for numeric clamping, linear interpolation, and RGB color blending.
   */
  class MathUtils {
    static clamp01(v) {
      return Math.max(0, Math.min(1, v));
    }

    static lerp(a, b, t) {
      return a + (b - a) * t;
    }

    static lerpColor(hexA, hexB, t) {
      const a = parseInt(hexA.slice(1), 16);
      const b = parseInt(hexB.slice(1), 16);
      const r = Math.round(MathUtils.lerp((a >> 16) & 255, (b >> 16) & 255, t));
      const g = Math.round(MathUtils.lerp((a >> 8) & 255, (b >> 8) & 255, t));
      const bl = Math.round(MathUtils.lerp(a & 255, b & 255, t));
      return `rgb(${r}, ${g}, ${bl})`;
    }
  }

  /**
   * Controls the fullscreen animated SVG Combined Cycle Power Plant scene.
   */
  class PlantSceneController {
    constructor(mfConfig) {
      this.mfConfig = mfConfig;
      this.peMin = mfConfig.PE.universe[0];
      this.peMax = mfConfig.PE.universe[1];

      this.stage = document.getElementById('plant-stage');
      this.skyTop = document.getElementById('sky-top');
      this.skyMid = document.getElementById('sky-mid');
      this.skyBot = document.getElementById('sky-bot');
      this.sunGroup = document.getElementById('sun-group');
      this.sunAura = document.getElementById('sun-aura');
      this.sunDisc = document.getElementById('sun-disc');
      this.cloudsGroup = document.getElementById('clouds-group');
      this.humidityHaze = document.getElementById('humidity-haze');
      this.windLines = document.getElementById('wind-lines');
      this.steamPlume = document.getElementById('steam-plume');
      this.genLed = document.getElementById('gen-led');
    }

    update(at, ap, rh, peM, peS) {
      const pe = (peM + peS) / 2;
      const [atMin, atMax] = this.mfConfig.AT.universe;
      const [apMin, apMax] = this.mfConfig.AP.universe;
      const [rhMin, rhMax] = this.mfConfig.RH.universe;

      const tAt = MathUtils.clamp01((at - atMin) / (atMax - atMin));
      const tAp = MathUtils.clamp01((ap - apMin) / (apMax - apMin));
      const tRh = MathUtils.clamp01((rh - rhMin) / (rhMax - rhMin));
      const tPe = MathUtils.clamp01((pe - this.peMin) / (this.peMax - this.peMin));

      this.updateSkyAndSun(tAt);
      this.updateHumidity(tRh);
      this.updateWind(tAp);
      this.updatePlantMachinery(tPe, tRh);

      return tPe;
    }

    updateSkyAndSun(tAt) {
      this.skyTop.setAttribute('stop-color', MathUtils.lerpColor('#121316', '#2b1a14', tAt));
      this.skyMid.setAttribute('stop-color', MathUtils.lerpColor('#22242a', '#572c1b', tAt));
      this.skyBot.setAttribute('stop-color', MathUtils.lerpColor('#3a3d45', '#8c4727', tAt));

      const sunScale = MathUtils.lerp(0.75, 1.35, tAt);
      this.sunDisc.setAttribute('r', (24 * sunScale).toFixed(1));
      this.sunAura.setAttribute('r', (88 * sunScale).toFixed(1));
      this.sunGroup.setAttribute('opacity', MathUtils.lerp(0.55, 1.0, tAt).toFixed(2));
    }

    updateHumidity(tRh) {
      this.cloudsGroup.setAttribute('opacity', MathUtils.lerp(0.18, 0.85, tRh).toFixed(2));
      this.humidityHaze.setAttribute('opacity', MathUtils.lerp(0.02, 0.28, tRh).toFixed(2));
    }

    updateWind(tAp) {
      const windDur = MathUtils.lerp(3.8, 1.1, tAp).toFixed(2) + 's';
      this.stage.style.setProperty('--wind-dur', windDur);
      this.windLines.setAttribute('opacity', MathUtils.lerp(0.18, 0.55, tAp).toFixed(2));
    }

    updatePlantMachinery(tPe, tRh) {
      const rotorDur = MathUtils.lerp(2.8, 0.38, tPe).toFixed(2) + 's';
      const flowDur = MathUtils.lerp(2.4, 0.45, tPe).toFixed(2) + 's';
      const pulseDur = MathUtils.lerp(2.2, 0.42, tPe).toFixed(2) + 's';
      const steamDur = MathUtils.lerp(4.8, 1.9, tPe).toFixed(2) + 's';

      this.stage.style.setProperty('--rotor-dur', rotorDur);
      this.stage.style.setProperty('--flow-dur', flowDur);
      this.stage.style.setProperty('--pulse-dur', pulseDur);
      this.stage.style.setProperty('--steam-dur', steamDur);

      this.steamPlume.setAttribute('opacity', MathUtils.lerp(0.35, 1.0, Math.max(tPe, tRh * 0.7)).toFixed(2));
      this.genLed.setAttribute('fill', tPe > 0.55 ? '#22c55e' : (tPe > 0.25 ? '#eab308' : '#ef4444'));
    }
  }

  /**
   * Renders membership function plots and Mamdani/Sugeno defuzzification charts on HTML5 Canvas.
   */
  class FuzzyChartRenderer {
    constructor(engine, mfConfig) {
      this.engine = engine;
      this.mfConfig = mfConfig;
      this.peMin = mfConfig.PE.universe[0];
      this.peMax = mfConfig.PE.universe[1];
      this.termColors = { Low: '#38bdf8', Medium: '#a855f7', High: '#f97316' };
      this.outputTermColors = ['#64748b', '#0ea5e9', '#a855f7', '#eab308', '#22c55e'];
    }

    drawHorizontalGrid(ctx, w, pad, toY) {
      ctx.strokeStyle = 'rgba(161, 161, 170, 0.12)';
      ctx.lineWidth = 1;
      [0, 0.5, 1].forEach((mu) => {
        const y = toY(mu);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(w - pad.r, y);
        ctx.stroke();
      });
    }

    drawInputMF(canvas, col, currentVal) {
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      const pad = { l: 28, r: 12, t: 12, b: 24 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      ctx.clearRect(0, 0, w, h);

      const cfg = this.mfConfig[col];
      const [uMin, uMax] = cfg.universe;
      const toX = (val) => pad.l + ((val - uMin) / (uMax - uMin)) * pw;
      const toY = (mu) => pad.t + (1 - mu) * ph;

      this.drawHorizontalGrid(ctx, w, pad, toY);

      const steps = 120;
      for (const [term, [type, params]] of Object.entries(cfg.terms)) {
        const color = this.termColors[term] || '#94a3b8';
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const xv = uMin + (i / steps) * (uMax - uMin);
          const mu = window.FuzzyEngine.evalMF(xv, type, params);
          const px = toX(xv);
          const py = toY(mu);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.lineTo(toX(uMax), toY(0));
        ctx.lineTo(toX(uMin), toY(0));
        ctx.closePath();
        ctx.fillStyle = color + '22';
        ctx.fill();
      }

      const curX = toX(currentVal);
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, pad.t);
      ctx.lineTo(curX, toY(0));
      ctx.stroke();
      ctx.setLineDash([]);

      for (const [term, [type, params]] of Object.entries(cfg.terms)) {
        const mu = window.FuzzyEngine.evalMF(currentVal, type, params);
        if (mu > 0.005) {
          ctx.beginPath();
          ctx.arc(curX, toY(mu), 4, 0, Math.PI * 2);
          ctx.fillStyle = this.termColors[term];
          ctx.fill();
          ctx.strokeStyle = '#18181b';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }

      ctx.fillStyle = '#a1a1aa';
      ctx.font = '10px sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(uMin, pad.l, h - 6);
      ctx.textAlign = 'right';
      ctx.fillText(uMax, w - pad.r, h - 6);
      ctx.fillText('1.0', pad.l - 4, toY(1) + 4);
      ctx.fillText('0.0', pad.l - 4, toY(0) + 3);
    }

    drawDefuzzification(canvas, res, actualPe = null) {
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      const pad = { l: 40, r: 20, t: 22, b: 28 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      ctx.clearRect(0, 0, w, h);

      const toX = (pe) => pad.l + ((pe - this.peMin) / (this.peMax - this.peMin)) * pw;
      const toY = (mu) => pad.t + (1 - mu) * ph;

      this.drawHorizontalGrid(ctx, w, pad, toY);

      this.engine.outputTerms.forEach((_, idx) => {
        ctx.beginPath();
        for (let i = 0; i < this.engine.gridSize; i++) {
          const px = toX(this.engine.yGrid[i]);
          const py = toY(this.engine.outMfGrid[idx][i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = this.outputTermColors[idx] + '66';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });

      const agg = res.mamdani.aggregated;
      ctx.beginPath();
      ctx.moveTo(toX(this.engine.yGrid[0]), toY(0));
      for (let i = 0; i < this.engine.gridSize; i++) {
        ctx.lineTo(toX(this.engine.yGrid[i]), toY(agg[i]));
      }
      ctx.lineTo(toX(this.engine.yGrid[this.engine.gridSize - 1]), toY(0));
      ctx.closePath();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.fill();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.stroke();

      const mx = toX(res.mamdani.pe);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(mx, pad.t);
      ctx.lineTo(mx, toY(0));
      ctx.stroke();
      ctx.setLineDash([]);

      const sx = toX(res.sugeno.pe);
      ctx.strokeStyle = '#fb923c';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sx, pad.t);
      ctx.lineTo(sx, toY(0));
      ctx.stroke();

      ctx.font = 'bold 11px sans-serif';
      ctx.fillStyle = '#38bdf8';
      ctx.textAlign = mx > w * 0.8 ? 'right' : 'left';
      ctx.fillText(`Mamdani: ${res.mamdani.pe.toFixed(2)} MW`, mx + (mx > w * 0.8 ? -6 : 6), pad.t + 12);

      ctx.fillStyle = '#fb923c';
      ctx.textAlign = sx > w * 0.8 ? 'right' : 'left';
      ctx.fillText(`Sugeno: ${res.sugeno.pe.toFixed(2)} MW`, sx + (sx > w * 0.8 ? -6 : 6), pad.t + 28);

      if (actualPe !== null) {
        const ax = toX(actualPe);
        ctx.strokeStyle = '#4ade80';
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ax, pad.t);
        ctx.lineTo(ax, toY(0));
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#4ade80';
        ctx.textAlign = ax > w * 0.8 ? 'right' : 'left';
        ctx.fillText(`Actual: ${actualPe.toFixed(2)} MW`, ax + (ax > w * 0.8 ? -6 : 6), pad.t + 44);
      }

      ctx.fillStyle = '#a1a1aa';
      ctx.font = '11px sans-serif';
      ctx.textAlign = 'center';
      for (let pe = Math.ceil(this.peMin / 10) * 10; pe <= this.peMax; pe += 15) {
        ctx.fillText(`${pe}`, toX(pe), h - 8);
      }
      ctx.textAlign = 'right';
      ctx.fillText('1.0', pad.l - 6, toY(1) + 4);
      ctx.fillText('0.0', pad.l - 6, toY(0) + 3);
    }
  }

  /**
   * Main application controller coordinating fuzzy inference, UI controls, scene, and diagnostics.
   */
  class SimulatorApp {
    constructor(modelData) {
      this.data = modelData;
      this.mfConfig = modelData.mfConfig;
      this.engine = new window.FuzzyEngine.CCPPFuzzyEngine(modelData);
      this.scene = new PlantSceneController(this.mfConfig);
      this.charts = new FuzzyChartRenderer(this.engine, this.mfConfig);

      this.activeSample = null;
      this.sampleCursor = 0;

      this.dom = {
        sliderAt: document.getElementById('slider-at'),
        sliderAp: document.getElementById('slider-ap'),
        sliderRh: document.getElementById('slider-rh'),
        valAt: document.getElementById('val-at'),
        valAp: document.getElementById('val-ap'),
        valRh: document.getElementById('val-rh'),
        minAt: document.getElementById('min-at'),
        maxAt: document.getElementById('max-at'),
        minAp: document.getElementById('min-ap'),
        maxAp: document.getElementById('max-ap'),
        minRh: document.getElementById('min-rh'),
        maxRh: document.getElementById('max-rh'),

        outMamdani: document.getElementById('out-mamdani'),
        outSugeno: document.getElementById('out-sugeno'),
        timeMamdani: document.getElementById('time-mamdani'),
        timeSugeno: document.getElementById('time-sugeno'),
        outDiff: document.getElementById('out-diff'),

        sampleBanner: document.getElementById('sample-banner'),
        sampleId: document.getElementById('sample-id'),
        sampleActual: document.getElementById('sample-actual'),
        sampleErrM: document.getElementById('sample-err-m'),
        sampleErrS: document.getElementById('sample-err-s'),
        btnRandomSample: document.getElementById('btn-random-sample'),
        btnClearSample: document.getElementById('btn-clear-sample'),

        muAt: document.getElementById('mu-at'),
        muAp: document.getElementById('mu-ap'),
        muRh: document.getElementById('mu-rh'),
        ctxAt: document.getElementById('ctx-at'),
        ctxAp: document.getElementById('ctx-ap'),
        ctxRh: document.getElementById('ctx-rh'),
        ctxMam: document.getElementById('ctx-mam'),
        ctxSug: document.getElementById('ctx-sug'),
        canvasAt: document.getElementById('canvas-mf-at'),
        canvasAp: document.getElementById('canvas-mf-ap'),
        canvasRh: document.getElementById('canvas-mf-rh'),
        canvasDefuzz: document.getElementById('canvas-defuzz'),

        activeRuleCount: document.getElementById('active-rule-count'),
        rulesTbody: document.getElementById('rules-tbody'),
        testCount: document.getElementById('test-count'),
        benchmarkTbody: document.getElementById('benchmark-tbody'),
        diagRegime: document.getElementById('diag-regime'),
        diagDomRule: document.getElementById('diag-dom-rule'),
        diagDelta: document.getElementById('diag-delta'),
        diagThermo: document.getElementById('diag-thermo'),
        outActivations: document.getElementById('out-activations'),
      };
    }

    init() {
      this.initControls();
      this.bindEvents();
      const sampleParam = parseInt(new URLSearchParams(window.location.search).get('sample'), 10);
      if (sampleParam) {
        this.loadSampleById(sampleParam);
      } else {
        this.update();
      }
    }

    setupSlider(slider, minEl, maxEl, col, defaultVal) {
      const [uMin, uMax] = this.mfConfig[col].universe;
      const unit = this.mfConfig[col].unit;
      slider.min = uMin;
      slider.max = uMax;
      slider.value = defaultVal;
      if (minEl) minEl.textContent = `${uMin} ${unit}`;
      if (maxEl) maxEl.textContent = `${uMax} ${unit}`;
    }

    initControls() {
      this.setupSlider(this.dom.sliderAt, this.dom.minAt, this.dom.maxAt, 'AT', 19.6);
      this.setupSlider(this.dom.sliderAp, this.dom.minAp, this.dom.maxAp, 'AP', 1013.3);
      this.setupSlider(this.dom.sliderRh, this.dom.minRh, this.dom.maxRh, 'RH', 73.3);

      this.dom.testCount.textContent = this.data.dataset.testCount.toLocaleString();
      const summary = this.data.evalSummary || {};
      this.dom.benchmarkTbody.innerHTML = Object.entries(summary)
        .map(([metric, vals]) => `<tr><td>${metric}</td><td>${vals.Mamdani}</td><td>${vals.Sugeno}</td></tr>`)
        .join('');
    }

    bindEvents() {
      [this.dom.sliderAt, this.dom.sliderAp, this.dom.sliderRh].forEach((sl) => {
        sl.addEventListener('input', () => {
          this.clearSample();
          this.update();
        });
      });

      this.dom.btnRandomSample.addEventListener('click', () => this.loadNextSample());
      this.dom.btnClearSample.addEventListener('click', () => {
        this.clearSample();
        this.update();
      });
    }

    loadNextSample() {
      const samples = this.data.testSamples;
      const sample = samples[this.sampleCursor % samples.length];
      this.sampleCursor = (this.sampleCursor + 7) % samples.length;
      this.applySample(sample);
    }

    loadSampleById(id) {
      const sample = this.data.testSamples.find((s) => s.id === id);
      if (sample) {
        this.applySample(sample);
      } else {
        this.update();
      }
    }

    applySample(sample) {
      this.activeSample = sample;

      this.dom.sliderAt.value = sample.at;
      this.dom.sliderAp.value = sample.ap;
      this.dom.sliderRh.value = sample.rh;

      this.dom.sampleId.textContent = sample.id;
      this.dom.sampleActual.textContent = `${sample.actualPe.toFixed(2)} MW`;
      this.dom.sampleBanner.classList.remove('hidden');
      this.update();
    }

    clearSample() {
      this.activeSample = null;
      this.dom.sampleBanner.classList.add('hidden');
    }

    update() {
      const at = parseFloat(this.dom.sliderAt.value);
      const ap = parseFloat(this.dom.sliderAp.value);
      const rh = parseFloat(this.dom.sliderRh.value);

      this.dom.valAt.textContent = `${at.toFixed(2)} °C`;
      this.dom.valAp.textContent = `${ap.toFixed(2)} hPa`;
      this.dom.valRh.textContent = `${rh.toFixed(2)} %`;

      const res = this.engine.infer(at, ap, rh);
      const tPe = this.scene.update(at, ap, rh, res.mamdani.pe, res.sugeno.pe);

      this.renderResults(res, tPe);
      this.renderDiagnostics(at, ap, rh, res);
      this.renderActiveRules(res.activeRules);
      this.renderSampleComparison(res);
    }

    renderResults(res, tPe) {
      this.dom.outMamdani.textContent = `${res.mamdani.pe.toFixed(2)} MW`;
      this.dom.outSugeno.textContent = `${res.sugeno.pe.toFixed(2)} MW`;
      if (this.dom.timeMamdani) this.dom.timeMamdani.textContent = `${res.mamdani.timeMs.toFixed(2)} ms`;
      if (this.dom.timeSugeno) this.dom.timeSugeno.textContent = `${res.sugeno.timeMs.toFixed(2)} ms`;
      this.dom.outDiff.textContent = `${Math.abs(res.sugeno.pe - res.mamdani.pe).toFixed(2)} MW`;
    }

    renderDiagnostics(at, ap, rh, res) {
      const fmtMu = (m) => `L:${m.Low.toFixed(2)} M:${m.Medium.toFixed(2)} H:${m.High.toFixed(2)}`;
      this.dom.muAt.textContent = fmtMu(res.memberships.AT);
      this.dom.muAp.textContent = fmtMu(res.memberships.AP);
      this.dom.muRh.textContent = fmtMu(res.memberships.RH);

      if (this.dom.ctxAt) this.dom.ctxAt.textContent = `${at.toFixed(2)} °C`;
      if (this.dom.ctxAp) this.dom.ctxAp.textContent = `${ap.toFixed(2)} hPa`;
      if (this.dom.ctxRh) this.dom.ctxRh.textContent = `${rh.toFixed(2)} %`;
      if (this.dom.ctxMam) this.dom.ctxMam.textContent = `${res.mamdani.pe.toFixed(2)} MW`;
      if (this.dom.ctxSug) this.dom.ctxSug.textContent = `${res.sugeno.pe.toFixed(2)} MW`;

      this.charts.drawInputMF(this.dom.canvasAt, 'AT', at);
      this.charts.drawInputMF(this.dom.canvasAp, 'AP', ap);
      this.charts.drawInputMF(this.dom.canvasRh, 'RH', rh);
      this.charts.drawDefuzzification(
        this.dom.canvasDefuzz,
        res,
        this.activeSample ? this.activeSample.actualPe : null
      );
      this.renderInsights(at, ap, rh, res);
    }

    renderInsights(at, ap, rh, res) {
      const avgPe = (res.mamdani.pe + res.sugeno.pe) / 2;
      const peMin = this.mfConfig.PE.universe[0];
      const peMax = this.mfConfig.PE.universe[1];
      const tPe = (avgPe - peMin) / (peMax - peMin);

      if (this.dom.diagRegime) {
        this.dom.diagRegime.textContent =
          tPe > 0.68 ? 'High Load' : (tPe > 0.34 ? 'Nominal Load' : 'Low Load');
      }

      if (this.dom.diagDomRule) {
        const top = res.activeRules[0];
        this.dom.diagDomRule.textContent = top
          ? `#${top.ruleNo} (${top.weight.toFixed(3)}) → ${top.mamdaniTerm}`
          : '—';
      }

      if (this.dom.diagDelta) {
        const diff = res.sugeno.pe - res.mamdani.pe;
        const pct = ((Math.abs(diff) / Math.max(1, res.mamdani.pe)) * 100).toFixed(2);
        const higher = diff >= 0 ? 'Sugeno +' : 'Mamdani +';
        this.dom.diagDelta.textContent = `${Math.abs(diff).toFixed(2)} MW (${higher}${pct}%)`;
      }

      if (this.dom.diagThermo) {
        const [atMin, atMax] = this.mfConfig.AT.universe;
        const tAt = (at - atMin) / (atMax - atMin);
        this.dom.diagThermo.textContent =
          tAt > 0.65
            ? 'High AT reduces air density & output'
            : tAt < 0.35
              ? 'Cool AT boosts mass flow & output'
              : 'Balanced AT · AP & RH fine-tuning';
      }

      if (this.dom.outActivations) {
        const terms = this.engine.outputTerms;
        const alphas = res.mamdani.alpha;
        const colors = this.charts.outputTermColors;
        this.dom.outActivations.innerHTML = terms
          .map((term, i) => {
            const val = alphas[i] || 0;
            const pct = Math.round(val * 100);
            const color = colors[i] || '#a1a1aa';
            return `
              <div class="act-row">
                <span class="act-label">${term}</span>
                <div class="act-track">
                  <div class="act-fill" style="width:${pct}%;background:${color};"></div>
                </div>
                <span class="act-val">${val.toFixed(2)}</span>
              </div>
            `;
          })
          .join('');
      }
    }

    renderActiveRules(activeRules) {
      this.dom.activeRuleCount.textContent = activeRules.length;
      this.dom.rulesTbody.innerHTML = activeRules
        .map((r) => {
          const pct = Math.round(r.weight * 100);
          return `
            <tr>
              <td>#${r.ruleNo}</td>
              <td>${r.antecedents[0]}</td>
              <td>${r.antecedents[1]}</td>
              <td>${r.antecedents[2]}</td>
              <td>
                <span class="strength-bar" style="width:${Math.max(4, pct * 0.7)}px"></span>
                ${r.weight.toFixed(3)}
              </td>
              <td>${r.mamdaniTerm}</td>
              <td>${r.sugenoOut.toFixed(2)} MW</td>
            </tr>
          `;
        })
        .join('');
    }

    renderSampleComparison(res) {
      if (!this.activeSample) return;
      const errM = this.activeSample.actualPe - res.mamdani.pe;
      const errS = this.activeSample.actualPe - res.sugeno.pe;
      this.dom.sampleErrM.textContent = `${errM >= 0 ? '+' : ''}${errM.toFixed(2)} MW`;
      this.dom.sampleErrS.textContent = `${errS >= 0 ? '+' : ''}${errS.toFixed(2)} MW`;
    }
  }

  const app = new SimulatorApp(window.CCPP_MODEL_DATA);
  app.init();
})();
