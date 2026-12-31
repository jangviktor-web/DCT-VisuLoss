// Web Worker：在后台线程跑压缩，不阻塞页面
importScripts('engine.js');
self.onmessage = function (e) {
  const { width, height, y, cb, cr, srcBlocks, srcQz, srcQzChroma, srcBw, srcBh, tier, subsampling } = e.data;
  try {
    const r = compressSmart({
      width, height,
      y: new Float64Array(y), cb: new Float64Array(cb), cr: new Float64Array(cr),
      srcBlocks: srcBlocks ? new Int32Array(srcBlocks) : null,
      srcQz, srcQzChroma, srcBw, srcBh, tier, subsampling,
      onProgress: p => self.postMessage({ type: 'progress', p })
    });
    self.postMessage({ type: 'done', bytes: r.bytes.buffer }, [r.bytes.buffer]);
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
