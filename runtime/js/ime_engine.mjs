/**
 * ime_engine.mjs - Zero-dependency pure JavaScript / ES Module runtime for .imebin v1
 *
 * Works natively in Web Browsers (fetch ArrayBuffer), Electron, and Node.js (fs.readFileSync)!
 * Loads the EXACT same .imebin file as C11/AVX2/NEON/WASM with embedded 12K CN-EN BPE tokenizer,
 * Q4_G32 + W8 dequantized matvec, KV-Cache, Backspace rollback, Ghost-Text, and candidate rescoring.
 */

const MAGIC = "IMEB0001";
const QUANT_Q4_G32 = 2;
const Q4_GROUP = 32;

export const TOK = {
  PAD: 0, BOS: 1, EOS: 2, PRE: 3, SUF: 4, MID: 5,
  APP_IM: 6, APP_DOC: 7, APP_CODE: 8, APP_SEARCH: 9,
};

const utf8Decoder = new TextDecoder("utf-8");
const utf8Encoder = new TextEncoder();

export class IMEModel {
  constructor(arrayBuffer) {
    const buf = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const magic = utf8Decoder.decode(buf.subarray(0, 8));
    if (magic !== MAGIC) throw new Error(`Invalid .imebin magic: ${magic}`);

    let off = 8;
    const u32 = () => { const v = dv.getUint32(off, true); off += 4; return v; };
    const f32 = () => { const v = dv.getFloat32(off, true); off += 4; return v; };

    this.version = u32();
    this.quantMode = u32();
    this.vocabSize = u32();
    this.embDim = u32();
    this.hiddenDim = u32();
    this.nLayers = u32();
    this.nHeads = u32();
    this.nKvHeads = u32();
    this.headDim = u32();
    this.ffnDim = u32();
    this.maxSeqLen = u32();
    this.mtpHeads = u32();
    this.ropeTheta = f32();
    this.rmsNormEps = f32();
    this.qkNorm = u32() !== 0;
    this.useBias = u32() !== 0;
    const tokOff = u32();
    const tokLen = u32();
    const wOff = u32();

    this._parseTokenizer(buf.subarray(tokOff, tokOff + tokLen));
    this._bindWeights(buf, wOff);
    this._initRoPE();
  }

  _parseTokenizer(blob) {
    const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
    let p = 0;
    const vocabSize = dv.getUint32(p, true); p += 4;
    const numMerges = dv.getUint32(p, true); p += 4;

    this.pieces = new Array(vocabSize);
    this.pieceToId = new Map();
    this.byteIds = new Uint16Array(256);

    for (let id = 0; id < vocabSize; id++) {
      const len = dv.getUint16(p, true); p += 2;
      const piece = utf8Decoder.decode(blob.subarray(p, p + len));
      p += len;
      this.pieces[id] = piece;
      this.pieceToId.set(piece, id);
      if (len === 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
        this.byteIds[parseInt(piece.slice(3, 5), 16)] = id;
      }
    }

    this.merges = new Map();
    for (let r = 0; r < numMerges; r++) {
      const a = dv.getUint16(p, true); p += 2;
      const b = dv.getUint16(p, true); p += 2;
      const ab = dv.getUint16(p, true); p += 2;
      this.merges.set((a << 16) | b, (r << 16) | ab);
    }
  }

  _bindWeights(buf, wOff) {
    const ab = buf.buffer;
    const base = buf.byteOffset;
    let pos = wOff;

    const readF32 = (n) => {
      const out = new Float32Array(ab, base + pos, n);
      pos += n * 4;
      return out;
    };
    const readW8 = (rows, cols) => {
      const scales = new Float32Array(ab, base + pos, rows);
      pos += rows * 4;
      const q = new Int8Array(ab, base + pos, rows * cols);
      pos += rows * cols;
      return { isQ4: false, rows, cols, scales, q };
    };
    const readQ4 = (rows, cols) => {
      const ng = cols / Q4_GROUP;
      const scales = new Float32Array(ab, base + pos, rows * ng);
      pos += rows * ng * 4;
      const packed = new Uint8Array(ab, base + pos, rows * (cols / 2));
      pos += rows * (cols / 2);
      return { isQ4: true, rows, cols, scales, packed };
    };
    const readLin = this.quantMode === QUANT_Q4_G32 ? readQ4 : readW8;

    this.tokenEmb = readW8(this.vocabSize, this.embDim);
    this.factorized = this.embDim !== this.hiddenDim;
    if (this.factorized) {
      this.embInProj = readW8(this.hiddenDim, this.embDim);
      this.embOutProj = readW8(this.embDim, this.hiddenDim);
    }
    this.outBias = this.useBias ? readF32(this.vocabSize) : null;

    const qDim = this.nHeads * this.headDim;
    const kvDim = this.nKvHeads * this.headDim;
    this.layers = [];
    for (let l = 0; l < this.nLayers; l++) {
      const attnNorm = readF32(this.hiddenDim);
      const ffnNorm = readF32(this.hiddenDim);
      const qNorm = this.qkNorm ? readF32(this.headDim) : null;
      const kNorm = this.qkNorm ? readF32(this.headDim) : null;
      this.layers.push({
        attnNorm, ffnNorm, qNorm, kNorm,
        qProj: readLin(qDim, this.hiddenDim),
        kProj: readLin(kvDim, this.hiddenDim),
        vProj: readLin(kvDim, this.hiddenDim),
        oProj: readLin(this.hiddenDim, qDim),
        gateProj: readLin(this.ffnDim, this.hiddenDim),
        upProj: readLin(this.ffnDim, this.hiddenDim),
        downProj: readLin(this.hiddenDim, this.ffnDim),
      });
    }
    this.finalNorm = readF32(this.hiddenDim);
    this.mtpNorms = [];
    this.mtpProjs = [];
    for (let k = 0; k < this.mtpHeads; k++) {
      this.mtpNorms.push(readF32(this.hiddenDim));
      this.mtpProjs.push(readW8(this.embDim, this.hiddenDim));
    }
  }

  _initRoPE() {
    const d2 = this.headDim / 2;
    this.ropeCos = new Float32Array(this.maxSeqLen * d2);
    this.ropeSin = new Float32Array(this.maxSeqLen * d2);
    for (let pos = 0; pos < this.maxSeqLen; pos++) {
      for (let i = 0; i < d2; i++) {
        const freq = 1.0 / Math.pow(this.ropeTheta, (2 * i) / this.headDim);
        const ang = pos * freq;
        this.ropeCos[pos * d2 + i] = Math.cos(ang);
        this.ropeSin[pos * d2 + i] = Math.sin(ang);
      }
    }
  }

  tokenize(text) {
    const norm = text.normalize("NFC").replace(/ /g, "▁");
    const specialRe = /<(?:PAD|BOS|EOS|PRE|SUF|MID|APP_IM|APP_DOC|APP_CODE|APP_SEARCH|RES[0-5])>/g;
    const preRe = /▁?[A-Za-z]+|[0-9]|[\u4e00-\u9fff]+|[▁\t\r\n]+|[^\u4e00-\u9fffA-Za-z0-9▁\t\r\n]/gu;

    const ids = [];
    let last = 0;
    for (const m of norm.matchAll(specialRe)) {
      if (m.index > last) this._encodeChunk(norm.slice(last, m.index), preRe, ids);
      const sid = this.pieceToId.get(m[0]);
      if (sid !== undefined) ids.push(sid);
      last = m.index + m[0].length;
    }
    if (last < norm.length) this._encodeChunk(norm.slice(last), preRe, ids);
    return ids;
  }

  _encodeChunk(chunk, preRe, outIds) {
    for (const m of chunk.matchAll(preRe)) {
      const span = m[0];
      const syms = [];
      for (const ch of span) {
        const id = this.pieceToId.get(ch);
        if (id !== undefined) {
          syms.push(id);
        } else {
          for (const b of utf8Encoder.encode(ch)) syms.push(this.byteIds[b]);
        }
      }
      while (syms.length >= 2) {
        let bestRank = 0xFFFF, bestMerged = 0, bestPos = -1;
        for (let i = 0; i < syms.length - 1; i++) {
          const v = this.merges.get((syms[i] << 16) | syms[i + 1]);
          if (v !== undefined) {
            const rank = v >>> 16;
            if (rank < bestRank) {
              bestRank = rank;
              bestMerged = v & 0xFFFF;
              bestPos = i;
            }
          }
        }
        if (bestPos < 0) break;
        syms[bestPos] = bestMerged;
        syms.splice(bestPos + 1, 1);
      }
      for (const s of syms) outIds.push(s);
    }
  }

  detokenize(ids) {
    const bytes = [];
    for (const id of ids) {
      if (id < 16 || id >= this.pieces.length) continue;
      const p = this.pieces[id];
      if (p.length === 6 && p.startsWith("<0x") && p.endsWith(">")) {
        bytes.push(parseInt(p.slice(3, 5), 16));
      } else {
        for (const b of utf8Encoder.encode(p.replace(/▁/g, " "))) bytes.push(b);
      }
    }
    return utf8Decoder.decode(new Uint8Array(bytes));
  }

  createContext() {
    return new IMEContext(this);
  }
}

function rmsNorm(out, x, w, dim, eps) {
  let ss = 0;
  for (let i = 0; i < dim; i++) ss += x[i] * x[i];
  const inv = 1.0 / Math.sqrt(ss / dim + eps);
  for (let i = 0; i < dim; i++) out[i] = x[i] * inv * w[i];
}

function matvecW8(y, M, x) {
  const { rows, cols, scales, q } = M;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) acc += q[base + c] * x[c];
    y[r] = acc * scales[r];
  }
}

function matvecQ4(y, M, x) {
  const { rows, cols, scales, packed } = M;
  const ng = cols / Q4_GROUP;
  const halfCols = cols >> 1;
  for (let r = 0; r < rows; r++) {
    let total = 0;
    const pRow = r * halfCols;
    const sRow = r * ng;
    for (let g = 0; g < ng; g++) {
      let gsum = 0;
      const pBase = pRow + (g << 4);
      const xBase = g << 5;
      for (let j = 0; j < 16; j++) {
        const b = packed[pBase + j];
        gsum += ((b & 0x0F) - 8) * x[xBase + (j << 1)] + ((b >> 4) - 8) * x[xBase + (j << 1) + 1];
      }
      total += gsum * scales[sRow + g];
    }
    y[r] = total;
  }
}

function matvecLin(y, M, x) {
  if (M.isQ4) matvecQ4(y, M, x);
  else matvecW8(y, M, x);
}

export class IMEContext {
  constructor(model) {
    this.m = model;
    const kvDim = model.nKvHeads * model.headDim;
    this.curLen = 0;
    this.history = new Uint16Array(model.maxSeqLen);
    this.kCache = new Float32Array(model.nLayers * model.maxSeqLen * kvDim);
    this.vCache = new Float32Array(model.nLayers * model.maxSeqLen * kvDim);
    this.x = new Float32Array(model.hiddenDim);
    this.xb = new Float32Array(model.hiddenDim);
    this.q = new Float32Array(model.nHeads * model.headDim);
    this.k = new Float32Array(kvDim);
    this.v = new Float32Array(kvDim);
    this.attOut = new Float32Array(model.nHeads * model.headDim);
    this.attScores = new Float32Array(model.maxSeqLen);
    this.hb1 = new Float32Array(model.ffnDim);
    this.hb2 = new Float32Array(model.ffnDim);
    this.zEmb = new Float32Array(model.embDim);
    this.lastHidden = new Float32Array(model.hiddenDim);
    this.lastLogits = new Float32Array(model.vocabSize);
  }

  reset() { this.curLen = 0; }

  _forwardStep(tokId, pos, computeLogits) {
    const m = this.m;
    const d = m.hiddenDim, hd = m.headDim, d2 = hd >> 1;
    const kvDim = m.nKvHeads * hd;
    const nRep = m.nHeads / m.nKvHeads;
    const invSqrt = 1.0 / Math.sqrt(hd);

    const eBase = tokId * m.embDim;
    const eScale = m.tokenEmb.scales[tokId];
    for (let i = 0; i < m.embDim; i++) this.zEmb[i] = m.tokenEmb.q[eBase + i] * eScale;
    if (m.factorized) matvecW8(this.x, m.embInProj, this.zEmb);
    else this.x.set(this.zEmb);

    const rOff = pos * d2;
    for (let l = 0; l < m.nLayers; l++) {
      const lv = m.layers[l];
      rmsNorm(this.xb, this.x, lv.attnNorm, d, m.rmsNormEps);
      matvecLin(this.q, lv.qProj, this.xb);
      matvecLin(this.k, lv.kProj, this.xb);
      matvecLin(this.v, lv.vProj, this.xb);

      if (m.qkNorm) {
        for (let qh = 0; qh < m.nHeads; qh++) {
          const sl = this.q.subarray(qh * hd, (qh + 1) * hd);
          rmsNorm(sl, sl, lv.qNorm, hd, m.rmsNormEps);
        }
        for (let kvh = 0; kvh < m.nKvHeads; kvh++) {
          const sl = this.k.subarray(kvh * hd, (kvh + 1) * hd);
          rmsNorm(sl, sl, lv.kNorm, hd, m.rmsNormEps);
        }
      }

      for (let qh = 0; qh < m.nHeads; qh++) {
        const off = qh * hd;
        for (let i = 0; i < d2; i++) {
          const x1 = this.q[off + i], x2 = this.q[off + i + d2];
          const c = m.ropeCos[rOff + i], s = m.ropeSin[rOff + i];
          this.q[off + i] = x1 * c - x2 * s;
          this.q[off + i + d2] = x1 * s + x2 * c;
        }
      }
      for (let kvh = 0; kvh < m.nKvHeads; kvh++) {
        const off = kvh * hd;
        for (let i = 0; i < d2; i++) {
          const x1 = this.k[off + i], x2 = this.k[off + i + d2];
          const c = m.ropeCos[rOff + i], s = m.ropeSin[rOff + i];
          this.k[off + i] = x1 * c - x2 * s;
          this.k[off + i + d2] = x1 * s + x2 * c;
        }
      }

      const lBase = l * m.maxSeqLen * kvDim;
      this.kCache.set(this.k, lBase + pos * kvDim);
      this.vCache.set(this.v, lBase + pos * kvDim);

      const nKeys = pos + 1;
      for (let qh = 0; qh < m.nHeads; qh++) {
        const kvh = Math.floor(qh / nRep);
        const qOff = qh * hd;
        let maxSc = -1e30;
        for (let t = 0; t < nKeys; t++) {
          const kOff = lBase + t * kvDim + kvh * hd;
          let dot = 0;
          for (let i = 0; i < hd; i++) dot += this.q[qOff + i] * this.kCache[kOff + i];
          dot *= invSqrt;
          this.attScores[t] = dot;
          if (dot > maxSc) maxSc = dot;
        }
        let sumE = 0;
        for (let t = 0; t < nKeys; t++) {
          const e = Math.exp(this.attScores[t] - maxSc);
          this.attScores[t] = e;
          sumE += e;
        }
        const invS = 1.0 / sumE;
        const oOff = qh * hd;
        this.attOut.fill(0, oOff, oOff + hd);
        for (let t = 0; t < nKeys; t++) {
          const w = this.attScores[t] * invS;
          const vOff = lBase + t * kvDim + kvh * hd;
          for (let i = 0; i < hd; i++) this.attOut[oOff + i] += w * this.vCache[vOff + i];
        }
      }

      matvecLin(this.xb, lv.oProj, this.attOut);
      for (let i = 0; i < d; i++) this.x[i] += this.xb[i];

      rmsNorm(this.xb, this.x, lv.ffnNorm, d, m.rmsNormEps);
      matvecLin(this.hb1, lv.gateProj, this.xb);
      matvecLin(this.hb2, lv.upProj, this.xb);
      for (let i = 0; i < m.ffnDim; i++) {
        const g = this.hb1[i];
        this.hb1[i] = (g / (1.0 + Math.exp(-g))) * this.hb2[i];
      }
      matvecLin(this.xb, lv.downProj, this.hb1);
      for (let i = 0; i < d; i++) this.x[i] += this.xb[i];
    }

    rmsNorm(this.lastHidden, this.x, m.finalNorm, d, m.rmsNormEps);
    if (computeLogits) {
      if (m.factorized) matvecW8(this.zEmb, m.embOutProj, this.lastHidden);
      else this.zEmb.set(this.lastHidden);
      matvecW8(this.lastLogits, m.tokenEmb, this.zEmb);
      if (m.outBias) {
        for (let v = 0; v < m.vocabSize; v++) this.lastLogits[v] += m.outBias[v];
      }
    }
  }

  feedTokens(ids) {
    for (let i = 0; i < ids.length; i++) {
      this.history[this.curLen] = ids[i];
      this._forwardStep(ids[i], this.curLen, i === ids.length - 1);
      this.curLen++;
    }
  }

  feedText(text, domainTok = 0) {
    const ids = [];
    if (this.curLen === 0) {
      ids.push(TOK.BOS);
      if (domainTok >= TOK.APP_IM && domainTok <= TOK.APP_SEARCH) ids.push(domainTok);
    }
    ids.push(...this.m.tokenize(text));
    this.feedTokens(ids);
  }

  rollback(n = 1) {
    this.curLen = Math.max(0, this.curLen - n);
    if (this.curLen > 0) this._forwardStep(this.history[this.curLen - 1], this.curLen - 1, true);
  }

  predictNext(topK = 5) {
    const V = this.m.vocabSize;
    let maxL = -1e30;
    for (let v = 0; v < V; v++) if (this.lastLogits[v] > maxL) maxL = this.lastLogits[v];
    let sum = 0;
    const probs = new Float32Array(V);
    for (let v = 0; v < V; v++) { probs[v] = Math.exp(this.lastLogits[v] - maxL); sum += probs[v]; }
    const best = [];
    for (let v = 16; v < V; v++) {
      const p = probs[v] / sum;
      if (best.length < topK || p > best[best.length - 1].prob) {
        best.push({ id: v, prob: p, text: this.m.detokenize([v]) });
        best.sort((a, b) => b.prob - a.prob);
        if (best.length > topK) best.pop();
      }
    }
    return best;
  }

  predictGhost(maxTokens = 6) {
    const savedLen = this.curLen;
    const savedLogits = new Float32Array(this.lastLogits);
    const gen = [];
    for (let step = 0; step < maxTokens; step++) {
      let bestId = TOK.EOS, bestVal = this.lastLogits[TOK.EOS];
      for (let v = 16; v < this.m.vocabSize; v++) {
        if (this.lastLogits[v] > bestVal) { bestVal = this.lastLogits[v]; bestId = v; }
      }
      if (bestId === TOK.EOS) break;
      gen.push(bestId);
      if (step + 1 < maxTokens && this.curLen < this.m.maxSeqLen) {
        this._forwardStep(bestId, this.curLen, true);
        this.curLen++;
      }
    }
    this.curLen = savedLen;
    this.lastLogits.set(savedLogits);
    return this.m.detokenize(gen);
  }
}
