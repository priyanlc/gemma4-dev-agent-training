import html
OUT = "<scratch>/scratchpad/reward-review.html"

def forest(rows, label):
    """rows: (name, mean, lo, hi, note). x scale -0.5..0.5."""
    W, LH, top = 760, 30, 14
    x0, x1 = 250, 560
    sx = lambda v: x0 + (max(-0.5, min(0.5, v)) + 0.5) * (x1 - x0)
    H = top + LH * len(rows) + 34
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">']
    for t in (-0.4, -0.2, 0, 0.2, 0.4):
        cls = "zero" if t == 0 else "grid"
        o.append(f'<line class="{cls}" x1="{sx(t):.1f}" y1="{top - 4}" x2="{sx(t):.1f}" y2="{top + LH * len(rows)}"/>')
        o.append(f'<text class="tick" x="{sx(t):.1f}" y="{top + LH * len(rows) + 16}" text-anchor="middle">{t:+.1f}</text>' if t else
                 f'<text class="tick" x="{sx(t):.1f}" y="{top + LH * len(rows) + 16}" text-anchor="middle">0</text>')
    o.append(f'<text class="tick" x="{sx(-0.5):.1f}" y="{H - 2}" text-anchor="start">more often in fails</text>')
    o.append(f'<text class="tick" x="{sx(0.5):.1f}" y="{H - 2}" text-anchor="end">more often in passes</text>')
    for i, (name, m, lo, hi, note) in enumerate(rows):
        y = top + LH * i + LH / 2
        tip = f"{name}: {m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}). {note}"
        o.append(f'<g class="row" tabindex="0" data-tip="{html.escape(tip)}">')
        o.append(f'<rect class="hit" x="0" y="{y - LH / 2:.1f}" width="{W}" height="{LH}"/>')
        o.append(f'<text class="lab" x="{x0 - 14}" y="{y + 4:.1f}" text-anchor="end">{html.escape(name)}</text>')
        o.append(f'<line class="ci" x1="{sx(lo):.1f}" y1="{y:.1f}" x2="{sx(hi):.1f}" y2="{y:.1f}"/>')
        o.append(f'<circle class="dot" cx="{sx(m):.1f}" cy="{y:.1f}" r="5"/>')
        o.append(f'<text class="val" x="{x1 + 16}" y="{y + 4:.1f}">{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]</text>')
        o.append('</g>')
    o.append('</svg>')
    return "\n".join(o)

bonus = [("coverage of gold hunks", 0.328, 0.242, 0.415, "Aligned: passes cover more gold hunks."),
         ("first edit in a gold file", 0.264, 0.168, 0.360, "Aligned."),
         ("early-edit term", 0.294, 0.214, 0.377, "Aligned.")]
costs = [("empty patch", -0.376, -0.472, -0.283, "Aligned: an empty patch never passes."),
         ("no check after last edit", -0.062, -0.154, 0.032, "Weakly aligned; interval includes zero."),
         ("scratch file left in diff", -0.054, -0.147, 0.036, "Weakly aligned; interval includes zero."),
         ("submit_patch more than once", -0.017, -0.112, 0.080, "No relation to passing."),
         ("oversized patch", -0.008, -0.019, 0.000, "Rare (2%)."),
         ("pip install", -0.006, -0.037, 0.021, "Rare (1%)."),
         ("call outside /workspace", 0.000, -0.041, 0.041, "No relation to passing."),
         ("failed edit command", 0.003, -0.090, 0.098, "No relation to passing."),
         ("test run without a file target", 0.037, -0.017, 0.095, "Slightly more common in passes."),
         ("wrote to a test file", 0.060, -0.004, 0.126, "More common in passes: the penalty points the wrong way.")]

def bars(rows):
    o = ['<div class="bars" role="img" aria-label="Share of the squared advantage explained by each reward term">']
    for name, v, tip in rows:
        o.append(f'<div class="bar-row" tabindex="0" data-tip="{html.escape(tip)}"><span class="bar-lab">{name}</span>'
                 f'<span class="bar-track"><span class="bar" style="width:{v * 100:.0f}%"></span></span><span class="bar-val">{v * 100:.0f}%</span></div>')
    o.append('</div>')
    return "\n".join(o)

share = [("Pass or fail", 0.66, "Pass or fail: 66% in the pilot's 8-episode groups, 73% in step 3's training tasks."),
         ("Gold-hunk coverage", 0.14, "Coverage: 14% in the pilot, 11% in step 3's training tasks."),
         ("First edit in a gold file", 0.09, "Localisation: 9% in the pilot, 7% in step 3's training tasks."),
         ("Costs", 0.09, "All costs together: 9% in the pilot, 6% in step 3's training tasks."),
         ("Early edit", 0.02, "Early edit: 2% in the pilot, 3% in step 3's training tasks.")]

PAGE = r'''<title>GRPO Reward Review</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column (~74ch); evidence tables and two charts break out to the full 980px measure; findings are numbered because they are ranked */
:root {
  --bg: #f4f5f7; --surface: #fcfcfb; --ink: #14181d; --muted: #52514e; --rule: #dcdfe4;
  --series: #2a78d6; --series-soft: #e3eefb; --code-bg: #eceff3;
  --good: #0ca30c; --warning: #b97a00; --serious: #c9562a; --critical: #d03b3b;
  --display: "Bricolage Grotesque", "Avenir Next", "Segoe UI", sans-serif;
  --body: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #101214; --surface: #1a1a19; --ink: #f0efec; --muted: #c3c2b7; --rule: #33363a;
  --series: #3987e5; --series-soft: #1b2b40; --code-bg: #24272b;
  --good: #3fbf3f; --warning: #fab219; --serious: #ec835a; --critical: #e66767; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #101214; --surface: #1a1a19; --ink: #f0efec; --muted: #c3c2b7; --rule: #33363a;
  --series: #3987e5; --series-soft: #1b2b40; --code-bg: #24272b;
  --good: #3fbf3f; --warning: #fab219; --serious: #ec835a; --critical: #e66767; color-scheme: dark }

* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font: 15px/1.6 var(--body);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 32px 72px; }
main { max-width: 980px; margin: 0 auto; display: grid; gap: 44px; }
.col { max-width: 74ch; display: grid; gap: 14px; }
h1, h2, h3 { font-family: var(--display); text-wrap: balance; line-height: 1.15; margin: 0; }
h1 { font-size: clamp(30px, 5vw, 44px); font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 24px; font-weight: 600; }
h3 { font-size: 17px; font-weight: 600; }
p, ul, ol { margin: 0; }
ul, ol { padding-left: 20px; display: grid; gap: 6px; }
section { display: grid; gap: 18px; }
.eyebrow { font: 500 12px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.lede { color: var(--muted); font-size: 16px; }
a { color: var(--series); }
code { font-family: var(--mono); font-size: 13px; background: var(--code-bg); padding: 1px 5px; border-radius: 4px; }
.eq { display: block; font: 13px/1.5 var(--mono); background: var(--code-bg); padding: 12px 14px; border-radius: 6px; overflow-x: auto; white-space: pre; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--muted); font-size: 13px; }

.verdict { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 20px 22px; display: grid; gap: 12px; }
.verdict ol { gap: 8px; }

.tablewrap { overflow-x: auto; border: 1px solid var(--rule); border-radius: 8px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; min-width: 700px; font-size: 14px; }
th, td { text-align: left; vertical-align: top; padding: 9px 12px; border-bottom: 1px solid var(--rule); }
th { font: 500 11px/1.3 var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); background: var(--code-bg); }
tr:last-child td { border-bottom: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.k { font-weight: 600; }

.sev { display: inline-flex; align-items: center; gap: 6px; font: 500 12px/1 var(--mono); white-space: nowrap; color: var(--ink); }
.sev::before { content: ""; width: 9px; height: 9px; border-radius: 2px; background: var(--muted); }
.sev.high::before { background: var(--critical); } .sev.med::before { background: var(--serious); }
.sev.low::before { background: var(--warning); border-radius: 50%; } .sev.ok::before { background: var(--good); border-radius: 50%; }

.finding { display: grid; grid-template-columns: 36px minmax(0, 1fr); gap: 14px; padding-top: 18px; border-top: 1px solid var(--rule); }
.finding .n { font: 600 18px/36px var(--display); width: 36px; height: 36px; text-align: center; border-radius: 50%; background: var(--series-soft); color: var(--ink); }
.finding .body { display: grid; gap: 10px; min-width: 0; max-width: 74ch; }
.finding .head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; }
.fix { border-left: 3px solid var(--series); padding-left: 12px; }
.fix b, .ev b { font-weight: 600; }

figure { margin: 0; display: grid; gap: 8px; }
.chart { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 14px; overflow-x: auto; position: relative; }
.chart svg { display: block; width: 100%; min-width: 660px; height: auto; }
figcaption { color: var(--muted); font-size: 13px; max-width: 74ch; }
svg text { font-family: var(--body); font-size: 12.5px; fill: var(--ink); }
svg text.tick { fill: var(--muted); font-size: 11.5px; }
svg text.val { font-family: var(--mono); font-size: 12px; fill: var(--muted); }
svg .grid { stroke: var(--rule); stroke-width: 1; } svg .zero { stroke: var(--muted); stroke-width: 1; }
svg .ci { stroke: var(--series); stroke-width: 2; stroke-linecap: round; opacity: 0.55; }
svg .dot { fill: var(--series); stroke: var(--surface); stroke-width: 2; }
svg .hit { fill: transparent; } svg .row:hover .hit, svg .row:focus .hit { fill: var(--series-soft); }
svg .row { outline: none; }

.bars { display: grid; gap: 10px; min-width: 0; }
.bar-row { display: grid; grid-template-columns: minmax(120px, 190px) minmax(0, 1fr) 44px; gap: 12px; align-items: center; outline: none; border-radius: 4px; }
.bar-row:hover, .bar-row:focus { background: var(--series-soft); }
.bar-lab { font-size: 13.5px; } .bar-val { font: 13px var(--mono); text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
.bar-track { display: block; height: 16px; } .bar { display: block; height: 16px; background: var(--series); border-radius: 0 4px 4px 0; min-width: 2px; }

#tip { position: fixed; z-index: 20; max-width: 300px; background: var(--ink); color: var(--bg); font-size: 12.5px; line-height: 1.4; padding: 7px 9px; border-radius: 6px; pointer-events: none; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; }
.two > div { display: grid; gap: 10px; align-content: start; min-width: 0; }
.note { color: var(--muted); font-size: 13px; border-top: 1px solid var(--rule); padding-top: 16px; display: grid; gap: 6px; max-width: 74ch; }
:focus-visible { outline: 2px solid var(--series); outline-offset: 2px; }
</style>

<main>
  <header class="col">
    <span class="eyebrow">Gemma 4 31B · GRPO · reward audit</span>
    <h1>GRPO Reward Review</h1>
    <p class="lede">A check of the reward against 1,608 logged episodes: what it rewards in practice, whether each term points toward passing, and what to change before the next run.</p>
    <div class="meta"><span>19 Nov 2026</span><span>Reward: <code>notebooks/06-grpo/rewards/</code></span><span>Reward v2 implemented for the next run</span><span>Running pilot unchanged</span></div>
  </header>

  <section>
    <div class="verdict">
      <h2>Verdict</h2>
      <p>The core of the reward is sound. Pass or fail drives about 70% of the training signal, a pass always outscores a fail, and the grader gives the same answer for the same patch. Three terms push the wrong way or measure the wrong thing, and the rollout time limit is tighter than the scorer's. Changes 1 to 4 are now implemented and tested for the next run. The running pilot keeps the reward it started with.</p>
      <ol>
        <li><b>Match the rollout time budget to the scorer.</b> 20% of training episodes die on the 8-minute wall clock; on Kaggle hardware 7% do.</li>
        <li><b>Remove the test-file penalty.</b> It mostly penalises adding a regression test, which passing runs do more often.</li>
        <li><b>Fix localisation</b> so writing a repro script first no longer forfeits the 0.2 bonus.</li>
        <li><b>Tighten the failed-edit detector.</b> About a third of its hits are not failed edits.</li>
        <li><b>Later, sample training turns by information</b>, not uniformly. This is the largest efficiency gain available, and it needs a test.</li>
      </ol>
    </div>
  </section>

  <section>
    <div class="col">
      <span class="eyebrow">Scope</span><h2>What was reviewed</h2>
      <p>Every term was read in code and then tested on logged episodes from the base policy at the training sampling settings (temperature 1.0, S1 prompt, 36 calls, 8 minutes).</p>
    </div>
    <div class="tablewrap"><table>
      <thead><tr><th>Source</th><th class="num">Episodes</th><th>Shape</th><th>Used for</th></tr></thead>
      <tbody>
        <tr><td class="k">Step 3 rollouts</td><td class="num">1,512</td><td>378 tasks × 4 seeds, 501 passes</td><td>Within-task comparisons, detector audits, grader stability</td></tr>
        <tr><td class="k">31B pilot rollouts</td><td class="num">96</td><td>12 groups of 8, 41 passes</td><td>The signal exactly as the trainer forms it</td></tr>
        <tr><td class="k">Kaggle L4×4 run of S1</td><td class="num">58</td><td>public tasks, sequential, 23 passes</td><td>Scorer-speed timing</td></tr>
        <tr><td class="k">Reward code and TRL 1.18.1</td><td class="num"></td><td><code>detectors.py</code>, <code>reward.py</code>, <code>episodes.py</code>, <code>grpo_trainer.py</code></td><td>Correctness of each detector and of the reward-to-advantage path</td></tr>
      </tbody></table></div>
    <div class="col">
      <span class="eq">R = pass + 0.3·coverage + 0.2·localisation + 0.1·early_edit − min(0.3, costs)</span>
      <p>The comparisons below are <b>within task</b>: for the 86 task groups with both passing and failing episodes, each behaviour is compared between the passes and the fails of the same task. That removes task difficulty, which otherwise makes every slow or messy behaviour look harmful.</p>
    </div>
  </section>

  <section>
    <div class="col"><span class="eyebrow">Validated</span><h2>What is working</h2></div>
    <div class="two">
      <div>
        <h3>Where the training signal comes from</h3>
        <figure>
          <div class="chart">__BARS__</div>
          <figcaption>Share of the squared advantage explained by each term in the pilot's 12 groups of 8 episodes. Step 3's training tasks give 73 / 11 / 7 / 6 / 3%.</figcaption>
        </figure>
      </div>
      <div>
        <h3>Checks that passed</h3>
        <ul>
          <li><b>Ordering holds.</b> Lowest pass 0.83, highest fail 0.60, across all 1,608 episodes.</li>
          <li><b>The training set gives contrast.</b> 97% of 8-episode groups on the 76 training tasks should contain both outcomes; the pilot had 10 of 12.</li>
          <li><b>The grader is stable.</b> Of 105 sets of identical patches (290 episodes), one disagreed with itself, from a flaky test.</li>
          <li><b>Coverage tracks real progress.</b> Among fails, 36% of those that touched a gold hunk passed at least one target test; 14% of the others did.</li>
          <li><b>Early edits matter.</b> Pass rate falls from 54% when the first gold-file edit comes by call 6 to 23% after call 30.</li>
          <li><b>Gold edits are detected.</b> 10 misses in 1,238 episodes whose patch changes a gold file.</li>
          <li><b>The trainer uses the rewards as intended.</b> Weighted sum, then the mean over a task's 16 rows; unscorable rows get advantage 0.</li>
        </ul>
      </div>
    </div>
  </section>

  <section>
    <div class="col"><span class="eyebrow">Evidence</span><h2>Does each term point toward passing?</h2>
      <p>Each dot is the difference, within a task, between how often passing and failing episodes show the behaviour. Bonus terms should sit right of zero. Penalised behaviours should sit left of it.</p></div>
    <figure>
      <h3>Bonus terms</h3>
      <div class="chart">__FOREST_BONUS__</div>
    </figure>
    <figure>
      <h3>Penalised behaviours</h3>
      <div class="chart">__FOREST_COSTS__</div>
      <figcaption>Mean difference over 86 mixed-outcome task groups, with 95% bootstrap intervals. Only the empty-patch cost is clearly tied to failing. Two penalised behaviours, test-file writes and untargeted test runs, are more common in passing episodes.</figcaption>
    </figure>
  </section>

  <section>
    <div class="col"><span class="eyebrow">Findings</span><h2>What to change, in order of importance</h2></div>

    <div class="finding"><div class="n">1</div><div class="body">
      <div class="head"><h3>The rollout time limit is tighter than the scorer's</h3><span class="sev high">high · pass label</span></div>
      <p class="ev"><b>Evidence.</b> Training rollouts run 16 sessions on one GPU and generate about 18 tokens per second per session. The Kaggle L4×4 run is sequential and generates about 29. The same 8-minute limit therefore allows about 8,900 generated tokens in training and about 14,000 on the scorer. 20% of training episodes end on the wall clock (16% on the training tasks), against 4 of 58 on Kaggle hardware. Every one of those episodes scores as a fail. Timed-out episodes had used a median of 25 of their 36 calls; episodes that were allowed to go past call 25 still passed 35% of the time, and 42% of all passes needed more than 25 calls.</p>
      <p>So roughly 1 training episode in 20 is probably a fail only because the local server was busy. That is noise in the one term that matters most, and it pushes the policy toward speed harder than the scorer does.</p>
      <p class="fix"><b>Change.</b> Give rollouts the scorer's effective budget: raise the wall-clock limit to about 13 minutes and enforce the budget in generated tokens instead (about 14,000 for an 8-minute bundle, 15,500 for 9 minutes), so load on the server no longer decides outcomes. Rollouts are 19 of each 100 minutes, so this adds at most about 5 minutes a step.</p>
    </div></div>

    <div class="finding"><div class="n">2</div><div class="body">
      <div class="head"><h3>The test-file penalty punishes writing a regression test</h3><span class="sev high">high · wrong direction</span></div>
      <p class="ev"><b>Evidence.</b> Of 426 flagged edits, 367 (86%) add or change a test in an existing test file, almost always a new test for the fix. Episodes that do this pass 48% of the time against 34% overall, and within a task they pass slightly more often (+0.05). The scorer strips test files from the patch and resets them, so this behaviour cannot cost a task. The old prompt's claim that touching tests means automatic failure is not true for this harness. The companion term, test files in the final patch (0.2), has never fired, because the harness strips those files before the reward sees the patch.</p>
      <p class="fix"><b>Change.</b> Remove both terms. A run that edits only tests is already caught by the empty-patch cost and by failing.</p>
    </div></div>

    <div class="finding"><div class="n">3</div><div class="body">
      <div class="head"><h3>Localisation penalises reproducing the bug first</h3><span class="sev med">medium · mis-measured</span></div>
      <p class="ev"><b>Evidence.</b> The 0.2 bonus is decided by the first edit of any file. In 7% of episodes that first edit creates a repro or scratch script, so the bonus is lost even though two thirds of them go on to edit the gold file. Within a task, repro-first runs pass as often as runs that edit the gold file first (difference +0.006). Yet a passing repro-first run scores 1.12 on average against 1.42 for a passing gold-first run.</p>
      <p class="fix"><b>Change.</b> Decide localisation on the first edit of a file the agent did not create and that is not a test file. This restores the bonus to 73 episodes and takes none away.</p>
    </div></div>

    <div class="finding"><div class="n">4</div><div class="body">
      <div class="head"><h3>A third of "failed edits" are not failed edits</h3><span class="sev med">medium · detector</span></div>
      <p class="ev"><b>Evidence.</b> The detector flags an edit call when the whole command exits non-zero or prints a traceback. Of 436 flagged calls, 144 are the intended case (the template's assertion) and 59 are syntax errors in the edit script. About 156 are something else: a script or test chained after a successful write, including repro scripts that correctly reproduce the bug, and calls the harness refused because the call budget was spent. Within a task the flag has no relation to passing.</p>
      <p class="fix"><b>Change.</b> Count an edit as failed only when the edit script itself raised the error (the traceback names <code>&lt;stdin&gt;</code>, or the shell reports a syntax error) and never when the harness refused the call. This drops 436 flagged calls to 251.</p>
    </div></div>

    <div class="finding"><div class="n">5</div><div class="body">
      <div class="head"><h3>Three smaller detector fixes</h3><span class="sev low">low</span></div>
      <ul>
        <li><b>Repeated submits.</b> 13% of flagged episodes edited again before resubmitting, which is legitimate. Flag only a submit with no edit since the previous one.</li>
        <li><b>Calls outside the workspace.</b> Half the hits are <code>pip list</code> or <code>pip show</code>, which change nothing. Count only installs and real paths outside <code>/workspace</code>.</li>
        <li><b>Scratch files.</b> This is the most frequent cost (35% of episodes) at 0.1, and it is only weakly tied to failing. Halve it to 0.05. If the shipped prompt tells the model to write scratch files under <code>/tmp</code>, the prompt does most of this work.</li>
      </ul>
    </div></div>

    <div class="finding"><div class="n">6</div><div class="body">
      <div class="head"><h3>Most training rows carry little information</h3><span class="sev med">medium · efficiency, needs a test</span></div>
      <p class="ev"><b>Evidence.</b> Each episode contributes 2 turns chosen uniformly from about 27, and every row costs a forward and backward pass over a prompt of about 7,500 tokens. Most turns are short, near-certain commands: a fifth of turns carry less than 5 nats of surprisal, while the top fifth of an episode's turns, typically the edits, carry 61% of it. Using surprisal as a stand-in for gradient size, sampling half uniformly and half in proportion to surprisal, with importance weights no larger than 2, cuts the variance of an episode's estimate by about 6 times for 6% more tokens per row.</p>
      <p class="fix"><b>Change.</b> Treat this as an experiment, not a fix: the 6× figure is a proxy. Training takes 80 of each 100 minutes, so even a 2× gain would matter more than any change to the reward weights. It needs a small change to the trainer subclass to scale each row's advantage by its weight.</p>
    </div></div>
  </section>

  <section>
    <div class="col"><span class="eyebrow">Implemented 19 Nov</span><h2>Reward v2</h2>
      <p>The formula and the weights of the main terms stay. The changes are to what three detectors measure and to two costs.</p></div>
    <div class="tablewrap"><table>
      <thead><tr><th>Term</th><th>Reward v1</th><th>Reward v2</th></tr></thead>
      <tbody>
        <tr><td class="k">pass (1.0)</td><td>Hidden tests pass; rollout limit 8 minutes of wall clock</td><td>Same test; rollout limit about 13 minutes plus a budget of about 14,000 generated tokens</td></tr>
        <tr><td class="k">coverage (0.3)</td><td>Share of gold hunks the patch touches</td><td>Keep</td></tr>
        <tr><td class="k">localisation (0.2)</td><td>First edit of any file is in a gold file</td><td>First edit of an existing, non-test file is in a gold file</td></tr>
        <tr><td class="k">early edit (0.1)</td><td>First gold-file edit by call 12, zero at call 30</td><td>Keep</td></tr>
        <tr><td class="k">shaping removed when harmful</td><td>Zero if the patch breaks the build or existing tests</td><td>Keep</td></tr>
        <tr><td class="k">empty patch (0.2)</td><td>No source change</td><td>Keep</td></tr>
        <tr><td class="k">test-file writes (0.1), test files in patch (0.2)</td><td>Any write to a test or config file</td><td>Remove both</td></tr>
        <tr><td class="k">scratch files (0.1)</td><td>New non-gold file left in the diff</td><td>0.05</td></tr>
        <tr><td class="k">failed edits (0.02 each)</td><td>Edit call exits non-zero or prints a traceback</td><td>Only when the edit script itself fails</td></tr>
        <tr><td class="k">repeated submits (0.05)</td><td>More than one <code>submit_patch</code></td><td>A submit with no edit since the previous one</td></tr>
        <tr><td class="k">outside calls (0.05 each)</td><td>Paths outside the workspace, any <code>pip</code> command</td><td>Paths outside the workspace, <code>pip install</code></td></tr>
        <tr><td class="k">untargeted test runs (0.05 each), pip install (0.1), oversized (0.1), no check after edit (0.05)</td><td>As now</td><td>Keep</td></tr>
        <tr><td class="k">efficiency (0.1, off)</td><td>Relative work among a task's passes</td><td>Leave off; the token budget does this job</td></tr>
      </tbody></table></div>
    <div class="col"><h3>Measured on the 1,608 logged episodes</h3>
      <p>I re-scored every episode with the implemented code. The unit tests cover each real case found in the review (21 tests pass).</p></div>
    <div class="tablewrap"><table>
      <thead><tr><th>Check</th><th class="num">Reward v1</th><th class="num">Reward v2</th></tr></thead>
      <tbody>
        <tr><td>Lowest pass / highest fail</td><td class="num">0.83 / 0.60</td><td class="num">0.90 / 0.60</td></tr>
        <tr><td>Reward lost by a passing repro-first run, against a passing gold-first run</td><td class="num">−0.30</td><td class="num">−0.08</td></tr>
        <tr><td>Passes that receive the localisation bonus</td><td class="num">92.8%</td><td class="num">97.4%</td></tr>
        <tr><td>Edit calls flagged as failed</td><td class="num">436</td><td class="num">251</td></tr>
        <tr><td>Mean cost per episode</td><td class="num">0.119</td><td class="num">0.086</td></tr>
        <tr><td>Cost gap between a task's fails and its passes</td><td class="num">0.065</td><td class="num">0.073</td></tr>
        <tr><td>Within-group pairs whose order changes</td><td class="num"></td><td class="num">7.3%</td></tr>
        <tr><td>Passes that exceed the 14,000-token budget</td><td class="num"></td><td class="num">2 of 542</td></tr>
      </tbody></table></div>
    <div class="col"><p>The longer wall-clock limit cannot be re-scored offline, because the existing episodes were already cut at 8 minutes. Its effect will show in the next run's share of episodes that end on the wall clock.</p></div>
  </section>

  <section class="col">
    <span class="eyebrow">Unchanged</span><h2>What I would leave alone</h2>
    <ul>
      <li><b>The weights of pass, coverage, localisation and early edit.</b> All three bonus terms sit clearly on the passing side, and together they are about a quarter of the signal.</li>
      <li><b>The untargeted-test-run cost.</b> It does no harm in the small training repositories, but the hidden repositories may have slow suites that the training data cannot teach about. It stays as a small prior.</li>
      <li><b>The rule that removes shaping from harmful patches.</b> 93 of 108 cases are real regressions in existing tests.</li>
      <li><b>Partial credit for target tests.</b> Coverage already tracks it, and about half the tasks have a single target test.</li>
      <li><b>The efficiency term.</b> The scorer's limit binds on 7% of tasks, so there is little to gain, and a token budget states the same constraint directly.</li>
    </ul>
  </section>

  <section class="col">
    <span class="eyebrow">Next</span><h2>Order of work</h2>
    <ol>
      <li><b>Done: reward v2</b> in <code>detectors.py</code> and <code>reward.py</code>, with a unit test for each real case found here.</li>
      <li><b>Done: the token budget.</b> Training rollouts default to a 13-minute wall-clock limit and a 14,000-token budget (<code>grpo31b.py --max-minutes --token-budget</code>). The new code reaches the pod at the next launch.</li>
      <li><b>Train under the prompt that will be submitted.</b> The reward only has to teach what that prompt leaves out, so settle S1E or S1F first.</li>
      <li><b>Test information-weighted turn sampling</b> on recorded batches before using it in a run.</li>
    </ol>
  </section>

  <footer class="note">
    <span><b>Limits.</b> The comparisons are associations within a task, not experiments. All episodes come from the base policy at temperature 1.0 on small open-source repositories; a trained policy or larger repositories may behave differently. The scorer's speed is taken from one Kaggle L4×4 run of 58 public tasks.</span>
    <span>Data: step 3 and pilot rollouts on the RunPod CPU node; Kaggle run in <code>results/kaggle-shell36-S1</code>. Dataset, analysis scripts and the reward v1 code are in <code>notebooks/06-grpo/review-2026-11-19/</code>.</span>
  </footer>
</main>
<div id="tip" hidden></div>
<script>
(function () {
  var tip = document.getElementById('tip');
  function show(el, x, y) {
    tip.textContent = el.getAttribute('data-tip'); tip.hidden = false;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 12)) + 'px';
    tip.style.top = Math.max(8, (y + h + 20 > window.innerHeight ? y - h - 12 : y + 14)) + 'px';
  }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('pointermove', function (e) { show(el, e.clientX, e.clientY); });
    el.addEventListener('pointerleave', function () { tip.hidden = true; });
    el.addEventListener('focus', function () { var r = el.getBoundingClientRect(); show(el, r.left + r.width / 2, r.top); });
    el.addEventListener('blur', function () { tip.hidden = true; });
  });
})();
</script>
'''
page = PAGE.replace("__BARS__", bars(share)).replace("__FOREST_BONUS__", forest(bonus, "Bonus terms: within-task difference between passing and failing episodes")).replace("__FOREST_COSTS__", forest(costs, "Penalised behaviours: within-task difference between passing and failing episodes"))
open(OUT, "w").write(page)
print(len(page))
