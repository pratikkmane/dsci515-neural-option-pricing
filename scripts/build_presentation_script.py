"""Builds docs/report/presentation_script.md (and .docx via pandoc) from the speaker notes of the 12-minute deck."""
import sys
from pptx import Presentation

DECK = "docs/report/Accurate_but_Inconsistent_Final_Presentation_12min.pptx"
OUT = "docs/report/presentation_script.md"
WPM = 130

TITLES = {1: "Title", 2: "Research question", 3: "How the project improved (feedback slide)", 4: "Option and the four rules",
          5: "AI pricers and why average error is not enough", 6: "The Lipschitz idea", 7: "How we tested",
          8: "Finding 1: same error, different rule-breaking", 9: "Finding 2: what the AI predicts", 10: "Finding 3: noise",
          11: "Finding 4: bigger networks", 12: "Can we fix it?", 13: "What we did not show", 14: "Demo",
          15: "The answer", 16: "Why it matters and thank you"}
CUES = {
    1: "Smile, pause one second, then speak. Click next after the question.",
    2: "Read the question slowly. It is the only wording we use all talk.",
    3: "Do not read the slide. Point at the two cards, then move on. Do not dwell: this is 30 seconds.",
    4: "Point at the four boxes in turn, one rule per beat. Pause after \"arbitrage\".",
    5: "Keep this one brisk. The key line is \"never told the four rules\".",
    6: "Slow down. This is the hardest idea. Use your hands: \"how big\" against \"how fast\".",
    7: "Point at the four step cards left to right, then glance at the table. Do not read the table.",
    8: "Point at the dots: same left-right position, far apart up and down.",
    9: "Say the two big numbers clearly: 92 to 99 percent, and 0.13 percent. Do not skip the caveat.",
    10: "Point at the bars: 0.3 to 4.6, then 0.1 to 1.4, then flat at 250,000.",
    11: "Three bars: 1.4, 6.1, 9.4. Mention the wide intervals.",
    12: "Read down the bars: 8.6, 6.0, 4.7, 0.58. Pause on 0.58, the one that works.",
    13: "Say this calmly and plainly. Being honest here is a strength, not an apology.",
    14: "OPTIONAL LIVE STEP, see the demo plan below. If the page is not open and awake, just say the script.",
    15: "Slow down. This is the answer, and the marks are here. Pause after \"When\", \"Why\" and \"Fix\".",
    16: "Finish on the one-line takeaway, then thank the audience and invite questions.",
}
DEMO = """## Demo plan for slide 14

The demo is hosted on a free Hugging Face Space that sleeps when idle and takes about a minute to wake. Whether a live demo fits the slot is not confirmed.

- **Before the session:** open `huggingface.co/spaces/Solar-Prince/Neural-Option-Pricing` in a tab, wait until it loads, and click through once. Keep that tab ready.
- **If the page is awake and time allows (about 45 seconds extra):** say "Let me show you one." Select the preset "Low initial variance, high vol of vol", keep the maturity slider at index 0 (0.1 years), and make sure the network to attack is the price network. Point at the implied density: parts below zero are negative probability. Then say "and with the arbitrage penalty the dips go away" and switch to the penalty model if the plot offers it.
- **If the page is slow or broken:** say the slide script only, and mention the link. Do not wait for it to load on stage.
- **Do not claim** the demo is evidence. It is one example network per model with clean labels.
"""

p = Presentation(DECK)
rows, tot = [], 0
t = 0.0
for i, s in enumerate(p.slides, 1):
    n = s.notes_slide.notes_text_frame.text.strip()
    w = len(n.split())
    sec = w / WPM * 60
    rows.append((i, n, w, sec, t))
    t += sec
    tot += w

def clock(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"

L = ["# Presentation script for Divya, 12-minute live talk (16 slides)", "",
     "Spoken text is in plain paragraphs. *Italic lines* are stage directions, not spoken. The same spoken text is in each slide's speaker notes in the .pptx.", "",
     f"Pace: about {WPM} words a minute, which is calm and clear. Total spoken text: **{tot} words, about {tot / WPM:.1f} minutes**, leaving about {12 - tot / WPM:.1f} minutes for slide changes, pauses and the optional live demo.", "",
     "## Timing checkpoints (clock starts at slide 1)", "", "Times count speaking only. Real time runs about 3 to 5 seconds per slide later, so you will arrive a little after each target.", "",
     "| Reach slide | Target time |", "|---|---|"]
for i, n, w, sec, st in rows:
    if i in (4, 7, 8, 12, 14, 15, 16):
        L.append(f"| {i} | {clock(st)} |")
L += ["", "If you are more than 30 seconds behind at slide 8, use the cut list at the end.", "",
      "Names to say: Heston (HESS-ton), Lipschitz (LIP-shits), Horvath (HOR-vat), Carr and Madan, no-arbitrage (say \"free money\" if you stumble).", ""]
for i, n, w, sec, st in rows:
    L += [f"## Slide {i}: {TITLES[i]} (about {int(round(sec))} s, {w} words, starts at {clock(st)})", "", f"*{CUES[i]}*", "", n, ""]
L.append(DEMO)
L += ["## If you run long: cut list, in this order", "",
      "1. Slide 7: skip the sentence about the three non-AI models and the reproduction (about 20 s).",
      "2. Slide 9: keep the caveat, drop \"Likely why\" detail (about 10 s).",
      "3. Slide 10: drop the ridge regression sentence (about 8 s).",
      "4. Slide 14: no live demo, read the slide script only (about 45 s saved).",
      "5. Slide 16: shorten the AI-use sentence to \"we used Claude and ChatGPT, and checked every number\" (about 10 s).",
      "", "Never cut: slide 2 (the question), slide 13 (what we did not show), slide 15 (the answer).", "",
      "## If you finish early", "",
      "Stay on slide 16 and take questions. Likely questions and safe answers are in `docs/report/qa_rehearsal.md`, including the list of things we must not claim.", ""]
open(OUT, "w").write("\n".join(L))
print(tot, round(tot / WPM, 1))
