// Build presentation/dqn_experiment_tree.pptx: all DQN experiments from
// EXPERIMENTS_DQN.md drawn as a git graph (branch = goal, commit = experiment).
// Run: NODE_PATH=<dir containing pptxgenjs> node presentation/make_experiment_tree.js
const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "dqn_experiment_tree.pptx");

const INK = "24292F";
const MUTED = "57606A";
const RESULT = { S: "1F883D", P: "BF8700", F: "CF222E" };

// Columns and rows (inches, 13.333 x 7.5 slide).
const X0 = 0.75;
const DX = (12.6 - X0) / 17;
const col = (c) => X0 + c * DX;
const LABEL_W = 0.82;

// Each half: Phase 1 on top, Phase 2 below. Lane A labels sit above the
// line, lane B labels below, so fork lines never cross a label.
const halves = [
  {
    top: 1.25,
    header: "Phase 1 · one drone learns to deliver (start: RWARE with a flight level)",
    main: [{ c: 0 }, { c: 17, label: "merge: 1 drone delivers (3×3 map, K = 3)", align: "right" }],
    mainEnd: 12.95,
    branches: [
      { name: "no-masking", color: "6E7781", lane: "A", from: { c: 0, lane: "M" }, commits: [
        [1, "2 drones", "0%", "F"], [2, "1 drone", "0%", "F"], [3, "1M steps", "0%", "F"],
        [4, "Longer\nexploration", "0%", "F"]] },
      { name: "easier-starts", color: "8250DF", lane: "B", from: { c: 4, lane: "A" }, commits: [
        [5, "Start\ncarrying box", "0%", "F"], [6, "1 step\nto goal", "100%", "S"],
        [7, "2 steps\nto goal", "100%", "S"], [8, "Turn +\n2 steps", "0%", "F"]] },
      { name: "smaller-map", color: "0EA5E9", lane: "A", from: { c: 8, lane: "B" }, commits: [
        [9, "3×3 map\n(rotation)", "0%", "F"], [10, "Compass\nmoves", "0%", "F"],
        [11, "Uniform\naction cost", "0%", "F"]] },
      { name: "action-masking", color: "0969DA", lane: "B", from: { c: 11, lane: "A" }, merge: 17, commits: [
        [12, "Action\nmasking", "40%", "P"], [13, "K = 3", "0%", "F"],
        [14, "Request\nfeatures", "80%", "P"], [15, "Req. feat.\nK = 3", "1.8 / 3", "P"],
        [16, "500k\nsteps", "40/40", "S"]] },
    ],
  },
  {
    top: 4.25,
    header: "Phase 2 · scale up",
    mainStart: 0.4,
    main: [{ c: 0 }, { c: 6, label: "merge: one-drone MVP (barrier map, all 5 boxes)", w: 3.6 },
           { c: 13, label: "merge: two drones deliver (K = 3 and K = 8)" }],
    mainEnd: 12.95,
    branches: [
      { name: "bigger-maps", color: "953800", lane: "A", from: { c: 0, lane: "M" }, merge: 6, commits: [
        [1, "5×5\nmap", "40/40", "S"], [2, "Barrier\nmap", "0/20", "F"],
        [3, "Task-target\nfeatures", "0/20", "F"], [4, "Barrier\n1M steps", "20/20", "S"],
        [5, "All 5\nboxes", "50/50", "S"]] },
      { name: "two-drones", color: "BF3989", lane: "A", from: { c: 6, lane: "M" }, commits: [
        [7, "2 drones\nbarrier", "3/20", "P"], [8, "Normalized\ncoords", "0/20", "F"],
        [9, "K = 8", "0/20", "F"], [10, "Joint\naction mask", "1/20", "F"]] },
      { name: "tune-dqn", color: "4338CA", lane: "B", from: { c: 10, lane: "A" }, merge: 13, commits: [
        [11, "Double DQN\n+ tuning", "60/60", "S"], [12, "Same,\nK = 8", "55/60", "S"]] },
      { name: "5x7-warehouse", color: "0E7490", lane: "A", from: { c: 13, lane: "M" }, deadEnd: true, commits: [
        [14, "5×7 map\n13 boxes", "0/60", "F"], [15, "Shaping\ncheck 3×5", "passed", "S"],
        [16, "Reward\nshaping", "0/60", "P"]] },
    ],
  },
];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "DQN experiment history as a git graph";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

const slide = pres.addSlide();
slide.background = { color: "FFFFFF" };

let n = 0;
const id = (kind) => `${kind}-${++n}`;

function line(x1, y1, x2, y2, color, width, extra = {}) {
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    line: { color, width, ...extra }, objectName: id("line"),
  });
}

function dot(x, y, d, fill) {
  slide.addShape(pres.shapes.OVAL, {
    x: x - d / 2, y: y - d / 2, w: d, h: d,
    fill: { color: fill }, line: { color: "FFFFFF", width: 1.5 }, objectName: id("commit"),
  });
}

function text(value, opts) {
  slide.addText(value, { isTextBox: true, margin: 0, fontFace: "Calibri", color: INK, ...opts });
}

// Title, subtitle and legend.
text("How we got drones to deliver: every DQN experiment as a git graph", {
  x: 0.5, y: 0.25, w: 12.3, h: 0.5, fontFace: "Cambria", fontSize: 28, bold: true,
});
text("Each branch is a goal, each commit one training run. Results: success rate or deliveries on held-out evaluation seeds.", {
  x: 0.5, y: 0.8, w: 8.4, h: 0.3, fontSize: 12, color: MUTED,
});
[["success", "S"], ["partial", "P"], ["failed", "F"]].forEach(([label, key], i) => {
  const x = 9.35 + i * 1.15;
  dot(x, 0.95, 0.18, RESULT[key]);
  text(label, { x: x + 0.15, y: 0.82, w: 0.9, h: 0.26, fontSize: 11, color: MUTED });
});

for (const half of halves) {
  const y = { M: half.top + 0.3, A: half.top + 1.2, B: half.top + 2.2 };

  // Main line and its merge commits.
  line(half.mainStart ?? col(0), y.M, half.mainEnd, y.M, INK, 4, { endArrowType: "triangle" });
  text(half.header, { x: 0.5, y: y.M - 0.36, w: 6.0, h: 0.26, fontSize: 12, bold: true });
  slide.addText("main", {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, isTextBox: true,
    x: col(0) + 0.14, y: y.M + 0.1, w: 0.5, h: 0.2, fill: { color: INK }, color: "FFFFFF",
    fontFace: "Courier New", fontSize: 10, bold: true, align: "center", valign: "middle",
    margin: 0, objectName: id("branch"),
  });

  for (const branch of half.branches) {
    const yl = y[branch.lane];
    const first = col(branch.commits[0][0]);
    const last = col(branch.commits[branch.commits.length - 1][0]);
    const forkX = col(branch.from.c);
    // Fork: straight down (or up) from the parent commit, then along the lane.
    line(forkX, y[branch.from.lane], forkX, yl, branch.color, 3);
    const end = branch.merge !== undefined ? col(branch.merge)
      : branch.deadEnd !== undefined ? last + 0.45 : last;
    line(forkX, yl, end, yl, branch.color, 3);
    if (branch.merge !== undefined) line(col(branch.merge), yl, col(branch.merge), y.M, branch.color, 3);
    if (branch.deadEnd !== undefined) {
      text("✕ stopped", { x: last + 0.5, y: yl - 0.13, w: 0.75, h: 0.26,
                          fontSize: 11, bold: true, color: MUTED });
    }

    // Branch tag between the lanes: below lane A, above lane B.
    const tagW = branch.name.length * 0.085 + 0.25;
    slide.addText(branch.name, {
      shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, isTextBox: true,
      x: first - 0.15, y: branch.lane === "A" ? yl + 0.14 : yl - 0.38, w: tagW, h: 0.24,
      fill: { color: branch.color }, color: "FFFFFF", fontFace: "Courier New", fontSize: 10,
      bold: true, align: "center", valign: "middle", margin: 0, objectName: id("branch"),
    });

    for (const [c, name, result, status] of branch.commits) {
      const x = col(c);
      dot(x, yl, 0.2, RESULT[status]);
      const above = branch.lane === "A";
      text([
        { text: name, options: { fontSize: 10, color: INK, breakLine: true } },
        { text: result, options: { fontSize: 10, bold: true, color: RESULT[status] } },
      ], {
        x: x - LABEL_W / 2, y: above ? yl - 0.62 : yl + 0.13, w: LABEL_W, h: 0.5,
        align: "center", valign: above ? "bottom" : "top", lineSpacingMultiple: 0.9,
      });
    }
  }

  for (const node of half.main) {
    dot(col(node.c), y.M, 0.28, INK);
    if (node.label) {
      const w = node.w ?? 3.4;
      const x = node.align === "right" ? col(node.c) + 0.15 - w : col(node.c) - w / 2;
      text(node.label, { x, y: y.M - 0.36, w, h: 0.26, fontSize: 11, bold: true,
                         align: node.align === "right" ? "right" : "center" });
    }
  }
}

slide.addNotes(
  "Read left to right, top row first. Phase 1: vanilla DQN without masking never delivered, even with " +
  "one drone and 1M steps. Easier starts showed DQN can learn one or two steps but not a turn. A smaller " +
  "3x3 map and compass moves still failed. Action masking gave the first deliveries from random starts; " +
  "request features and 500k steps made one drone reliable (40/40). Phase 2: bigger maps worked for one " +
  "drone with 1M steps (one-drone MVP, 50/50). Two drones failed with default DQN (best 3/20); " +
  "normalized coordinates and a joint mask did not help. Tuning DQN (Double DQN, bigger network, slower " +
  "target updates, longer exploration) solved two drones: 60/60 at K = 3 and 55/60 at K = 8 over three " +
  "seeds. The 5x7 warehouse failed; reward shaping helped only one seed, so we stopped it."
);

pres.writeFile({ fileName: OUT }).then(() => {
  // Drop ZIP folder entries; some cloud services refuse files that have them.
  try { require("child_process").execSync(`zip -dq "${OUT}" '*/'`); } catch (e) { /* none present */ }
  console.log(`Wrote ${OUT}`);
});
