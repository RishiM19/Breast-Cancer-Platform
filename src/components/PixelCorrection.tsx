import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { API_BASE, responseError, pixelCoordinatesUrl } from '../lib/api';

type Point = { x: number; y: number };
type Tool = 'Box' | 'Adjust box' | 'Freehand' | 'Eraser';
type SavedRevision = { revision: number; created_at?: string; reviewer_id?: string };
type Selection = { width: number; height: number; mask: string; revision: number; history: SavedRevision[] };
const ink = '#32d74b';

function packSelection(canvas: HTMLCanvasElement) {
  const { width, height } = canvas;
  const rgba = canvas.getContext('2d')!.getImageData(0, 0, width, height).data;
  const bytes = new Uint8Array(Math.ceil(width * height / 8));
  let count = 0;
  const sample: Point[] = [];
  for (let i = 0; i < width * height; i++) {
    if (rgba[i * 4 + 3]) {
      bytes[i >> 3] |= 1 << (i % 8);
      count++;
      if (sample.length < 6) sample.push({ x: i % width, y: Math.floor(i / width) });
    }
  }
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return { mask: btoa(binary), count, sample };
}

function restoreSelection(canvas: HTMLCanvasElement, saved: Selection) {
  if (canvas.width !== saved.width || canvas.height !== saved.height) {
    throw new Error('Saved selection dimensions differ from this scan.');
  }
  const bytes = atob(saved.mask);
  const ctx = canvas.getContext('2d')!;
  const image = ctx.createImageData(canvas.width, canvas.height);
  let count = 0;
  const sample: Point[] = [];
  for (let i = 0; i < canvas.width * canvas.height; i++) {
    if (bytes.charCodeAt(i >> 3) & (1 << (i % 8))) {
      image.data.set([50, 215, 75, 255], i * 4);
      count++;
      if (sample.length < 6) sample.push({ x: i % canvas.width, y: Math.floor(i / canvas.width) });
    }
  }
  ctx.putImageData(image, 0, 0);
  return { count, sample };
}

function rectangle(a: Point, b: Point) {
  return { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y),
    width: Math.abs(a.x - b.x) + 1, height: Math.abs(a.y - b.y) + 1 };
}

export function PixelCorrection({ caseId, src, reviewerId, onDirty, onRevision }: {
  caseId: string; src: string; reviewerId: string; onDirty: (dirty: boolean) => void;
  onRevision: (revision: number | undefined) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const stroke = useRef<{ id: number; start: Point; last: Point } | null>(null);
  const revision = useRef(0);
  const [size, setSize] = useState<{ width: number; height: number }>();
  const [preview, setPreview] = useState<ReturnType<typeof rectangle>>();
  const [location, setLocation] = useState<Point>();
  const [summary, setSummary] = useState<{ count: number; sample: Point[] }>();
  const [history, setHistory] = useState<SavedRevision[]>([]);
  const [tool, setTool] = useState<Tool>('Box');
  const adjustment = useRef<{ id: number; x: number; y: number; corner?: string;
    box: ReturnType<typeof rectangle> } | null>(null);
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [message, setMessage] = useState('');
  const url = `${API_BASE}/patients/${encodeURIComponent(caseId)}/pixel-correction`;

  useEffect(() => {
    if (!size) return;
    const controller = new AbortController();
    async function load() {
      setReady(false);
      try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error(await responseError(response));
        const saved: Selection | null = await response.json();
        if (controller.signal.aborted) return;
        if (saved) setSummary(restoreSelection(canvas.current!, saved));
        setHistory(saved?.history ?? []);
        revision.current = saved?.revision ?? 0;
        onRevision(saved?.revision);
        setMessage(saved ? 'Saved pixel selection loaded.' : '');
        setReady(true);
      } catch (error) {
        if (!controller.signal.aborted) setMessage(error instanceof Error ? error.message : 'Could not load pixels.');
      }
    }
    void load();
    return () => controller.abort();
  }, [url, size, onRevision]);

  function markEdited() {
    setDirty(true);
    onDirty(true);
    setMessage('Unsaved pixel changes.');
  }

  function applyBox() {
    if (!preview) return;
    const ctx = canvas.current!.getContext('2d')!;
    ctx.fillStyle = ink;
    ctx.fillRect(preview.x, preview.y, preview.width, preview.height);
    setPreview(undefined);
  }

  function adjustBox(e: PointerEvent<HTMLDivElement>) {
    setLocation(point(e));
    const drag = adjustment.current;
    if (!drag || drag.id !== e.pointerId || !size) return;
    const bounds = canvas.current!.getBoundingClientRect();
    const dx = Math.round((e.clientX - drag.x) * size.width / bounds.width);
    const dy = Math.round((e.clientY - drag.y) * size.height / bounds.height);
    const { box, corner } = drag;
    const clamp = (v: number, max: number) => Math.max(0, Math.min(v, max));
    if (!corner) {
      setPreview({ ...box, x: clamp(box.x + dx, size.width - box.width), y: clamp(box.y + dy, size.height - box.height) });
    } else {
      const right = box.x + box.width - 1, bottom = box.y + box.height - 1;
      const west = corner.endsWith('w'), north = corner.startsWith('n');
      setPreview(rectangle({ x: west ? right : box.x, y: north ? bottom : box.y }, {
        x: clamp((west ? box.x : right) + dx, size.width - 1),
        y: clamp((north ? box.y : bottom) + dy, size.height - 1),
      }));
    }
  }

  function point(e: PointerEvent<HTMLElement>): Point {
    const el = canvas.current!;
    const rect = el.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(el.width - 1, Math.floor((e.clientX - rect.left) * el.width / rect.width))),
      y: Math.max(0, Math.min(el.height - 1, Math.floor((e.clientY - rect.top) * el.height / rect.height))),
    };
  }

  function draw(e: PointerEvent<HTMLCanvasElement>, end = false) {
    const next = point(e);
    setLocation(next);
    const drag = stroke.current;
    if (!drag || drag.id !== e.pointerId) return;
    const ctx = e.currentTarget.getContext('2d')!;
    ctx.fillStyle = ink;
    if (tool === 'Box') {
      const box = rectangle(drag.start, next);
      setPreview(box);
      if (!end) return;
    } else {
      const dx = next.x - drag.last.x, dy = next.y - drag.last.y;
      const steps = Math.max(1, Math.abs(dx), Math.abs(dy));
      for (let i = 0; i <= steps; i++) {
        const x = Math.round(drag.last.x + dx * i / steps), y = Math.round(drag.last.y + dy * i / steps);
        if (tool === 'Eraser') ctx.clearRect(x, y, 1, 1);
        else ctx.fillRect(x, y, 1, 1);
      }
    }
    drag.last = next;
    markEdited();
    if (end) stroke.current = null;
  }

  async function save() {
    const el = canvas.current!;
    setSaving(true);
    try {
      applyBox();
      if (tool === 'Adjust box') setTool('Box');
      const { mask, count, sample } = packSelection(el);
      const response = await fetch(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ width: el.width, height: el.height, mask, revision: revision.current, reviewer_id: reviewerId.trim() || null }) });
      if (!response.ok) throw new Error(await responseError(response));
      const saved: SavedRevision = await response.json();
      revision.current = saved.revision;
      onRevision(saved.revision);
      setSummary({ count, sample });
      setHistory(previous => [saved, ...previous]);
      setDirty(false);
      onDirty(false);
      setMessage(`Saved ${count} selected pixel${count === 1 ? '' : 's'}.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not save pixels.');
    } finally { setSaving(false); }
  }

  return <section className="l-card">
    <h2>Pixel correction</h2>
    <p>{tool === 'Adjust box' ? 'Drag the box to move it or drag a corner to resize it.' :
      'Click to mark one pixel, or drag to select a region on the scan.'}</p>
    <div className="l-actions" style={{ margin: '12px 0' }}>
      {(['Box', 'Adjust box', 'Freehand', 'Eraser'] as const).map(name =>
        <button type="button" key={name} aria-pressed={tool === name} disabled={!ready || saving || (name === 'Adjust box' && !preview)}
          className={`l-button ${tool === name ? 'l-button-primary' : ''}`} onClick={() => setTool(name)}>{name}</button>)}
    </div>
    <div style={{ position: 'relative', width: 'fit-content', maxWidth: '100%', margin: 'auto' }}>
      <img src={src} alt="Original scan for pixel correction" draggable={false}
        style={{ display: 'block', maxWidth: '100%', maxHeight: 650, width: 'auto', height: 'auto' }}
        onLoad={e => setSize({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })}
        onError={() => setMessage('The original scan could not be displayed.')} />
      {size && <canvas ref={canvas} width={size.width} height={size.height} aria-label="Scan pixel selection"
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', opacity: 0.65,
          touchAction: 'none', cursor: 'crosshair', imageRendering: 'pixelated' }}
        onPointerDown={e => {
          if (!ready || saving || stroke.current || e.button !== 0 || tool === 'Adjust box') return;
          applyBox();
          e.currentTarget.setPointerCapture(e.pointerId);
          const start = point(e);
          stroke.current = { id: e.pointerId, start, last: start };
          draw(e);
        }} onPointerMove={e => draw(e)} onPointerUp={e => draw(e, true)}
        onLostPointerCapture={e => {
          if (stroke.current?.id === e.pointerId) { stroke.current = null; setPreview(undefined); }
        }} />}
      {size && preview && <div onPointerDown={e => {
          if (e.button !== 0 || adjustment.current) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          adjustment.current = { id: e.pointerId, x: e.clientX, y: e.clientY, box: preview, corner: (e.target as HTMLElement).dataset.corner };
        }} onPointerMove={adjustBox} onPointerUp={adjustBox} onLostPointerCapture={() => { adjustment.current = null; }}
        style={{ position: 'absolute', pointerEvents: tool === 'Adjust box' ? 'auto' : 'none',
        touchAction: 'none', cursor: 'move', background: 'rgba(50,215,75,.65)',
        left: `${preview.x / size.width * 100}%`, top: `${preview.y / size.height * 100}%`,
        width: `${preview.width / size.width * 100}%`, height: `${preview.height / size.height * 100}%` }}>
        {tool === 'Adjust box' && ['nw', 'ne', 'sw', 'se'].map(corner => <span key={corner} data-corner={corner}
          style={{ position: 'absolute', width: 10, height: 10, border: '2px solid #32d74b', background: 'white',
            top: corner.startsWith('n') ? -5 : 'calc(100% - 5px)', left: corner.endsWith('w') ? -5 : 'calc(100% - 5px)',
            cursor: `${corner}-resize` }} />)}
      </div>}
    </div>
    {size && <div className="l-helper" style={{ marginTop: 8 }}>
      <p>Original scan: {size.width} × {size.height} pixels. Coordinates start at (0, 0) in the top-left.</p>
      {location && <p>Pointer (x, y): ({location.x}, {location.y})</p>}
      {preview && <p>Selected box: ({preview.x}, {preview.y}) to ({preview.x + preview.width - 1}, {preview.y + preview.height - 1}), inclusive.</p>}
    </div>}
    <div className="l-actions" style={{ marginTop: 12 }}>
      <button type="button" className="l-button" disabled={!ready || saving} onClick={() => {
        const el = canvas.current!;
        el.getContext('2d')!.clearRect(0, 0, el.width, el.height);
        setPreview(undefined);
        setLocation(undefined);
        if (tool === 'Adjust box') setTool('Box');
        markEdited();
      }}>Clear selection</button>
      <button type="button" className="l-button l-button-primary" disabled={!ready || !dirty || saving}
        onClick={save}>{saving ? 'Saving pixels…' : 'Save pixels'}</button>
    </div>
    <p role="status">{message}</p>
    {summary && <p>Saved selection: {summary.count} pixels{summary.sample.length > 0 &&
      ` · ${summary.sample.map(p => `(${p.x}, ${p.y})`).join(', ')}${summary.count > summary.sample.length ? ', …' : ''}`}</p>}
    {history.length > 0 && <details className="l-limitations"><summary>Saved pixel coordinates</summary>
      <ul>{history.map(entry => <li key={entry.revision}>
        <a className="underline" href={pixelCoordinatesUrl(caseId, entry.revision)}>Download revision {entry.revision} (JSON)</a>
        {entry.created_at && ` · ${new Date(entry.created_at).toLocaleString()}`}{entry.reviewer_id && ` · ${entry.reviewer_id} (unverified)`}
      </li>)}</ul>
    </details>}
  </section>;
}
