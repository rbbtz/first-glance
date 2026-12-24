import "@fontsource-variable/rethink-sans";
import "./style.css";
import { type KeyboardEvent, type PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { type Box, cells, inside, type Looks, maskOf, settle, stops, unpack, verdict, where } from "./eyes";
import { forModel, type Mode, overlap, type Paint, paint, prepare } from "./picture";
import proof from "./proof.json";
import ready from "./samples.json";
import type { Answer, Ask } from "./worker";

type Sample = { id: keyof typeof ready; name: string; about: string; w: number; h: number; box: Box; boxName: string };
const SAMPLES: Sample[] = [
  {
    id: "poster",
    name: "A poster",
    about: "May Milton, Henri de Toulouse-Lautrec, 1895. Cleveland Museum of Art, CC0.",
    w: 682,
    h: 900,
    box: { x: 0.03, y: 0.0, w: 0.93, h: 0.33 },
    boxName: "her name and face",
  },
  {
    id: "map",
    name: "A map",
    about: "Shady Side, a walking map from my own portfolio, 2026.",
    w: 1280,
    h: 800,
    box: { x: 0.02, y: 0.4, w: 0.3, h: 0.28 },
    boxName: "the walking times",
  },
  {
    id: "dots",
    name: "A web page",
    about: "Four Tries, a study of AI agents from my own portfolio, 2026.",
    w: 1280,
    h: 800,
    box: { x: 0.57, y: 0.05, w: 0.42, h: 0.46 },
    boxName: "the model list",
  },
  {
    id: "phone",
    name: "A phone screen",
    about: "The same study on a phone, 2026.",
    w: 780,
    h: 1600,
    box: { x: 0.05, y: 0.29, w: 0.9, h: 0.42 },
    boxName: "the model list",
  },
];
const MODES: [Mode, string][] = [
  ["eyes", "Through their eyes"],
  ["heat", "Heat"],
  ["plain", "Plain"],
];
const pct = (n: number) => (n > 0 && n < 0.01 ? "under 1%" : `${Math.round(n * 100)}%`);
type Design = { name: string; about: string; paint: Paint; one: Looks; three: Looks; ms?: number };

let worker: Worker | undefined;
let asked = 0;
/** Sends a design to the model and waits for its two maps. */
function look(pixels: Uint8ClampedArray, mask: Float32Array) {
  worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module", name: new URL("glance.onnx", document.baseURI).href });
  const w = worker;
  const id = ++asked;
  return new Promise<Answer>((done, fail) => {
    const hear = ({ data }: MessageEvent<Answer>) => {
      if (data.id !== id) return;
      w.removeEventListener("message", hear);
      if (data.one && data.three) done(data);
      else fail(new Error("model"));
    };
    w.addEventListener("message", hear);
    w.postMessage({ id, pixels, mask } satisfies Ask);
  });
}

function Tool() {
  const [design, setDesign] = useState<Design>();
  const [sample, setSample] = useState<Sample | undefined>(SAMPLES[0]);
  const [mode, setMode] = useState<Mode>("eyes");
  const [late, setLate] = useState(false);
  const [box, setBox] = useState<Box>(SAMPLES[0].box);
  const [boxName, setBoxName] = useState(SAMPLES[0].boxName);
  const [status, setStatus] = useState("");
  const [problem, setProblem] = useState("");
  const [over, setOver] = useState(false);
  const view = useRef<HTMLCanvasElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const time = useRef(0);
  const latest = useRef(0);

  useEffect(() => {
    if (!sample) return;
    const mine = ++latest.current;
    const img = new Image();
    img.src = `samples/${sample.id}.jpg`;
    img
      .decode()
      .then(() => {
        if (mine !== latest.current) return;
        setDesign({
          name: sample.name,
          about: sample.about,
          paint: prepare(img, img.naturalWidth, img.naturalHeight),
          one: unpack(ready[sample.id][0]),
          three: unpack(ready[sample.id][1]),
        });
        setBox(sample.box);
        setBoxName(sample.boxName);
      })
      .catch(() => mine === latest.current && setProblem("The sample did not load. Check your connection and pick it again."));
  }, [sample]);

  // Slide between the two moments, unless the reader prefers less motion.
  useEffect(() => {
    const el = view.current;
    const c = el?.getContext("2d");
    if (!el || !c || !design) return;
    const p = design.paint;
    if (el.width !== p.w || el.height !== p.h) {
      el.width = p.w;
      el.height = p.h;
    }
    const goal = late ? 1 : 0;
    const from = time.current;
    const long = from === goal || matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 500;
    const start = performance.now();
    let id = 0;
    const step = () => {
      const t = long ? Math.min(1, (performance.now() - start) / long) : 1;
      time.current = from + (goal - from) * t * t * (3 - 2 * t);
      const k = time.current;
      paint(
        c,
        p,
        design.one.map((v, i) => v + (design.three[i] - v) * k),
        mode,
        k,
      );
      if (t < 1) id = requestAnimationFrame(step);
    };
    step();
    return () => cancelAnimationFrame(id);
  }, [design, mode, late]);

  const open = useCallback(async (file: File | undefined | null) => {
    if (!file) return;
    const mine = ++latest.current;
    setProblem("");
    setStatus("Reading your design");
    try {
      const bitmap = await createImageBitmap(file);
      if (Math.max(bitmap.width, bitmap.height) / Math.min(bitmap.width, bitmap.height) > 4) throw new Error("shape");
      setStatus("Loading the model. The first time takes a few seconds");
      const at = settle(bitmap.width, bitmap.height);
      const a = await look(forModel(bitmap, bitmap.width, bitmap.height), maskOf(cells(at)));
      if (mine !== latest.current) return;
      setSample(undefined);
      setDesign({
        name: "Your design",
        about: `${file.name}. It stayed on your device.`,
        paint: prepare(bitmap, bitmap.width, bitmap.height),
        one: a.one as Looks,
        three: a.three as Looks,
        ms: a.ms,
      });
      setBox({ x: 0.35, y: 0.4, w: 0.3, h: 0.2 });
      setBoxName("your box");
    } catch (e) {
      if (mine !== latest.current) return;
      const why = e instanceof Error ? e.message : "";
      setProblem(
        why === "shape"
          ? "That picture is very long and thin. Crop it to about one screen and try again."
          : why === "model"
            ? "The model did not load. Check your connection and try again."
            : "That file did not open as a picture. A PNG, JPG or WebP will work.",
      );
    } finally {
      if (mine === latest.current) setStatus("");
    }
  }, []);
  useEffect(() => {
    const paste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
      if (f) open(f);
    };
    addEventListener("paste", paste);
    return () => removeEventListener("paste", paste);
  }, [open]);

  const at = useMemo(() => design && cells(settle(design.paint.w, design.paint.h)), [design]);
  const path = useMemo(() => (design && at ? stops(design.one, design.three, at) : []), [design, at]);
  const held = design && at ? inside(late ? design.three : design.one, at, box) : { looks: 0, area: 0 };

  // Drag anywhere on the design to draw a box.
  const drag = useRef<{ x: number; y: number }>(undefined);
  const spot = (e: PointerEvent) => {
    const b = (frame.current as HTMLDivElement).getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)), y: Math.min(1, Math.max(0, (e.clientY - b.top) / b.height)) };
  };
  const down = (e: PointerEvent) => {
    if (e.button || e.pointerType === "touch") return;
    drag.current = spot(e);
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    const a = drag.current;
    if (!a) return;
    const b = spot(e);
    if (Math.hypot(a.x - b.x, a.y - b.y) < 0.02) return;
    setBox({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) });
    setBoxName("your box");
  };
  const tap = (e: PointerEvent) => {
    // A tap on a touch screen moves the box there. Dragging still scrolls the page.
    const p = spot(e);
    setBox((b) => ({ ...b, x: Math.min(1 - b.w, Math.max(0, p.x - b.w / 2)), y: Math.min(1 - b.h, Math.max(0, p.y - b.h / 2)) }));
    setBoxName("your box");
  };
  const keys = (e: KeyboardEvent) => {
    const [dx, dy] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key] ?? [0, 0];
    if (!dx && !dy) return;
    e.preventDefault();
    const s = 0.02;
    setBox((b) =>
      e.shiftKey
        ? { ...b, w: Math.min(1 - b.x, Math.max(0.04, b.w + dx * s)), h: Math.min(1 - b.y, Math.max(0.04, b.h + dy * s)) }
        : { ...b, x: Math.min(1 - b.w, Math.max(0, b.x + dx * s)), y: Math.min(1 - b.h, Math.max(0, b.y + dy * s)) },
    );
    setBoxName("your box");
  };

  return (
    <section
      className={`tool${over ? " over" : ""}`}
      id="try"
      aria-label="Try it"
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        open(e.dataTransfer.files[0]);
      }}
    >
      <div className="pick">
        <label className="file">
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              open(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          Open your design
        </label>
        <p>or drop it here, paste it, or start with one of these</p>
        <div className="samples">
          {SAMPLES.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={sample === s}
              onClick={() => {
                setProblem("");
                setSample(s);
              }}
            >
              <img src={`samples/${s.id}.jpg`} alt="" width={s.w} height={s.h} />
              {s.name}
            </button>
          ))}
        </div>
        <p role="status" className="status">
          {status}
        </p>
        {problem && (
          <p role="alert" className="problem">
            {problem}
          </p>
        )}
      </div>

      <div className="stage">
        <div className="bar">
          <fieldset className="when">
            <legend>Moment</legend>
            <button type="button" className="one" aria-pressed={!late} onClick={() => setLate(false)}>
              First second
            </button>
            <button type="button" className="three" aria-pressed={late} onClick={() => setLate(true)}>
              First three seconds
            </button>
          </fieldset>
          <fieldset className="modes">
            <legend>View</legend>
            {MODES.map(([m, name]) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>
                {name}
              </button>
            ))}
          </fieldset>
        </div>
        <div className="mat">
          <div
            className="frame"
            ref={frame}
            style={
              {
                aspectRatio: `${design?.paint.w ?? 682} / ${design?.paint.h ?? 900}`,
                "--shape": (design?.paint.w ?? 682) / (design?.paint.h ?? 900),
              } as React.CSSProperties
            }
            onPointerDown={down}
            onPointerMove={move}
            onPointerUp={(e) => {
              if (e.pointerType === "touch") tap(e);
              drag.current = undefined;
            }}
            onPointerCancel={() => {
              drag.current = undefined;
            }}
          >
            <canvas
              ref={view}
              role="img"
              aria-label={
                design ? `${design.name}. People will probably look at the ${path.map((s) => where(s.x, s.y).toLowerCase()).join(", then the ")}.` : "Loading"
              }
            />
            {/* biome-ignore lint/a11y/useSemanticElements: a box that can be moved with the arrow keys has no native element */}
            <div
              className="box"
              role="group"
              // biome-ignore lint/a11y/noNoninteractiveTabindex: the arrow keys move and resize it
              tabIndex={0}
              aria-label="Measuring box. Arrow keys move it, and Shift with an arrow key resizes it."
              onKeyDown={keys}
              style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` }}
            />
            {path.map((s, i) => (
              <i key={`${s.x},${s.y}`} className={s.first ? "stop first" : "stop"} style={{ left: `${s.x * 100}%`, top: `${s.y * 100}%` }} aria-hidden="true">
                {i + 1}
              </i>
            ))}
          </div>
        </div>
        <p className="about">{design?.about ?? "\u00a0"}</p>
      </div>

      <div className="read">
        <h2>
          <b>{pct(held.looks)}</b> of looks land on {boxName}
        </h2>
        <p>
          It covers {pct(held.area)} of the design. {verdict(held.looks, held.area)}
        </p>
        <p className="how mouse">Drag on the design to measure a button, a logo or a headline.</p>
        <p className="how touch">Tap the design to move the box onto a button, a logo or a headline.</p>
        <h3>Likely order</h3>
        <ol>
          {path.map((s) => (
            <li key={`${s.x},${s.y}`} className={s.first ? "first" : ""}>
              <span>{where(s.x, s.y)}</span>
              <em>{pct(s.share)}</em>
            </li>
          ))}
        </ol>
        <p className="small">Red spots win the first second. Green spots come next. Percentages cover the area around each spot over three seconds.</p>
      </div>
    </section>
  );
}

function Pair({ e }: { e: (typeof proof.examples)[number] }) {
  const el = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = el.current;
    if (!c) return;
    // Draw each one as it comes near the screen, so the page opens quickly.
    const watch = new IntersectionObserver(
      ([seen]) => {
        if (!seen.isIntersecting) return;
        watch.disconnect();
        overlap(c, unpack(e.model), unpack(e.real), e.box);
      },
      { rootMargin: "400px" },
    );
    watch.observe(c);
    return () => watch.disconnect();
  }, [e]);
  return (
    <figure>
      <div>
        <canvas ref={el} width={e.box[2] * 6} height={e.box[3] * 6} role="img" aria-label={`Model and real eyes on a ${e.kind} design, match ${e.match}`} />
      </div>
      <figcaption>
        {({ desktop: "Desktop app", mobile: "Phone app", poster: "Poster", web: "Web page" } as Record<string, string>)[e.kind]} <b>{e.match.toFixed(2)}</b>
      </figcaption>
    </figure>
  );
}

function App() {
  const { model, usual, perfect } = proof.score;
  const ranks = ["A good one", "A typical one", "A poor one"];
  const scores: [string, number, number, number][] = [
    ["Its top spot is a place people really looked most", model.hit3, usual.hit3, perfect.hit3],
    ["Share of real looks inside the tenth it marks", model.held3, usual.held3, perfect.held3],
    ["Match with the full map of real looks", model.match3, usual.match3, perfect.match3],
  ];
  return (
    <main>
      <header>
        <h1>
          <span>You</span> <span>read this</span> <span>before this</span> <span>and only then this line</span>
        </h1>
        <p>
          I trained a small model on where 62 people really looked. Give it a design and it predicts what they would see first. Everything runs in your browser,
          so your work never leaves your device.
        </p>
      </header>
      <Tool />

      <section className="proof">
        <div className="words">
          <h2>Black is where it was right</h2>
          <p>
            I kept {proof.tested} designs out of training. Here the model's guess for the most-looked-at fifth of a design is red. The same fifth from real eye
            tracking is green. Where they overlap, the colors make black.
          </p>
        </div>
        {[0, 1, 2].map((r) => (
          <div className="row" key={r}>
            <h3>{ranks[r]}</h3>
            <div>
              {proof.examples
                .filter((_, i) => i % 3 === r)
                .map((e) => (
                  <Pair key={e.kind} e={e} />
                ))}
            </div>
          </div>
        ))}
      </section>

      <section className="score">
        <h2>{Math.round(model.hit3 * 100)} times in 100, its top spot is one people really looked at</h2>
        <p>
          "Usual spot" is the simple rival: guess the same average place for every web page, poster or app. Any model worth using has to beat it. "Perfect" is
          the best score anyone could get.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th scope="col">Over the first three seconds</th>
                <th scope="col">This model</th>
                <th scope="col">Usual spot</th>
                <th scope="col">Perfect</th>
              </tr>
            </thead>
            <tbody>
              {scores.map(([name, a, b, c], i) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  {[a, b, c].map((v, k) => (
                    // biome-ignore lint/suspicious/noArrayIndexKey: three fixed columns
                    <td key={k}>{i < 2 ? pct(v) : v.toFixed(2)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="notes">
        <div>
          <h3>Where it learned</h3>
          <p>
            <a href="https://zenodo.org/records/8010312">UEyes</a> by Yue Jiang and colleagues, 2023, shared under CC BY 4.0. It records 62 people looking at
            1,980 posters, web pages, desktop apps and phone apps. I trained on {proof.trained.toLocaleString("en-US")} of them.
          </p>
        </div>
        <div>
          <h3>How big it is</h3>
          <p>
            The model is 3.4 MB, about the size of one phone photo. It starts from MobileNetV3, a network built for phones, and stores each weight in a single
            byte. The engine that runs it is larger and loads only when you open a design.
          </p>
        </div>
        <div>
          <h3>What it cannot tell you</h3>
          <p>
            People in the study were just looking. Someone hunting for a price behaves differently. It has no idea whether a design is good, and the order of
            spots is my estimate from two maps. Test with real people before a big decision.
          </p>
        </div>
        <p>
          Built by <a href="https://github.com/rbbtz">Rob Betz</a>. <a href="https://github.com/rbbtz/first-glance">Read the code</a>.
        </p>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root") as HTMLElement).render(<App />);
