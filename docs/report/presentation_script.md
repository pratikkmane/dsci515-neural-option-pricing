# Recording script, 12-minute version (16 slides)

Speak at about 130 words a minute. The same text is in each slide's speaker notes. Slides 11 and 16 of the 21-slide deck were merged into others; see the table at the end.

## Slide 1: Title (about 15 s, 33 words)

Hello everyone. I am Pratik, presenting for our team of three, with Roshan and Divya. Our project starts from one simple question: can an AI be right on average and still be wrong?

## Slide 2: Research question (about 25 s, 55 words)

Here is our research question, and it stays the same for the whole talk. When and why does an accurate AI pricer still break the pricing rules? Accurate means low average error. The pricing rules are the no-arbitrage rules I explain in a moment. You will see this question in the footer of every slide.

## Slide 3: Feedback (Divya's slide, kept) (about 33 s, 71 words)

Before the content, a word on the professor's feedback. First, the narrative was hard to follow. So the question now comes first, in one fixed wording, it sits in every footer, and each section links back to it. Second, he suggested Lipschitz continuity. We use it as a speed limit on prices, it explains why we train on slopes and bends, and it gives one idea that fits all the findings.

## Slide 4: Option and the four rules (about 47 s, 102 words)

An option is a ticket to buy a stock later at a price you lock in today, the strike. A lower strike, or more time, makes the ticket cost more. Four rules must hold. One: a higher strike never gives a higher price. Two: the price curve bends upwards, otherwise it implies a negative probability. Three: more time never makes the ticket cheaper. Four: a speed limit. Raise the strike by one dollar and the price drops by at most one dollar. That is the Lipschitz rule. If any rule breaks, someone can build a trade with guaranteed profit. That is arbitrage.

## Slide 5: AI pricers and why average error is not enough (about 39 s, 85 words)

Why does this matter? Banks swap the slow, exact Heston formula for a fast neural network, from Horvath and co-authors in 2021. It answers in milliseconds, and banks reprice thousands of times a day. The network is trained to get each price close to the answer key, and it is judged on its average error. It is never told the four rules. So a model can look great on paper and still hand out free money and negative probabilities. That is the gap we studied.

## Slide 6: Lipschitz idea (about 49 s, 107 words)

Now the Lipschitz idea. It simply means a speed limit on change. The price itself has one: it can drop by at most one dollar per dollar of strike. The AI's mistakes need one too. A tiny mistake that wiggles fast can still break the bend rule. The safe zone is where the mistake's wiggle speed stays below the room the true curve has, and that room is almost zero for short tickets and far strikes. So average error measures how big the mistakes are, not how fast they wiggle. That is our explanation, and I will be clear later that we did not measure it directly.

## Slide 7: How we tested (about 52 s, 112 words)

How did we test it? Four steps. One: exact Heston prices are our answer key, so we need no human labels. Two: we ran 482 trainings, changing one thing at a time, with three to ten seeds each. Three: a rule checker, tuned on exact surfaces, with zero false alarms in 31.7 million checks. Four: we compare average error with the share of surfaces that break a rule. The table lists what we changed: data size, label noise, what the AI outputs, network size and the training loss. We first reproduced the original network, at 0.18 percent average error, so our starting point really is accurate. We also compared three non-AI models.

## Slide 8: Finding 1 (about 30 s, 64 words)

Finding one. Across 23 settings with almost the same average error, the share of surfaces that break a rule runs from 0.2 percent to 9.4 percent. Each dot is one setting. Dots at the same left to right position are equally accurate, yet they sit far apart up and down. So you cannot tell when a pricer breaks the rules from its average error.

## Slide 9: Finding 2 (about 43 s, 93 words)

Finding two: what the AI predicts matters most. Networks that predict the raw price have a tiny price error, as low as 0.0003, yet 92 to 99 percent of their surfaces break a rule. The same inputs with implied volatility as the target break a rule on at most 0.13 percent. A likely reason is that error on raw prices barely notices the far strikes, where prices are tiny, but that is where the shape of the curve is decided. One caveat: the volatility networks are larger and had their own training budget.

## Slide 10: Finding 3 (about 40 s, 87 words)

Finding three: noise hurts the rules more than accuracy. For the base network from the paper, with 2,000 training surfaces, 2 percent label noise raises the share of rule-breaking surfaces from 0.3 to 4.6 percent, about fifteen times, while the average error rises only 30 percent. With 10,000 surfaces it is 0.1 to 1.4 percent. With 250,000 surfaces the effect disappears. Ridge regression is worse, 3 to 23 percent at 2,000. So noisy data plus too little of it is when an accurate AI breaks the rules.

## Slide 11: Finding 4 (about 31 s, 67 words)

Finding four: bigger networks learn the noise. At 10,000 surfaces with 2 percent label noise, the paper's width of 30 breaks a rule on 1.4 percent of surfaces, width 128 on 6.1 percent and width 256 on 9.4 percent. The bigger networks are no more accurate, and with clean labels every size stays at or below 0.2 percent. These use five seeds, so the intervals are wide.

## Slide 12: Fix: penalty works, slopes do not (about 52 s, 113 words)

Can we fix it? We tried two repairs on the raw price network, with 5,000 surfaces and three seeds. Plain training breaks a rule on 8.6 percent of checks. Training on exact slopes and bends only brings that to 6.0 percent, and slopes alone to 4.7, even though the bend error falls by about 75 percent. A rule penalty, which punishes violations at random points, reaches 0.58 percent, under our 1 percent target. A very strong penalty gives 0.02 percent but doubles the price error. So our third hypothesis, that derivatives fix it more cheaply, is not supported. One caveat: the derivative loss acts only at the 88 grid points, the penalty everywhere.

## Slide 13: What we did not show (about 42 s, 91 words)

Now what we did not show. The paper's own network is mostly fine: with clean data it breaks a rule on only 0.1 to 0.3 percent of surfaces, none inside the normal range. Our checker and our penalty skip the minus-one slope bound, so we cannot say any AI respects the speed limit. The Lipschitz explanation fits every finding, but we did not measure the constants. And some tests use only three to five seeds, with only one pricing model, Heston. So the rule-breaking is real, but it needs a trigger.

## Slide 14: Demo (about 42 s, 91 words)

You can try this yourself. The demo is a web page where you move the Heston settings and a ticket length, compare the exact price with four trained models, and look for dips below zero in the implied density, which are negative probabilities. A button searches 300 settings for a model's worst case. A good sequence is maturity 0.1, the raw price network, and then the same network with the rule penalty. These are single example networks, so the demo illustrates and is not evidence. The evidence is the 482 runs.

## Slide 15: The answer (about 51 s, 111 words)

So, the answer. When: when the AI is trained on raw prices, on noisy data with too few examples, or when it is bigger than it needs to be. Why: our reading is that average error checks how big mistakes are, not how fast they wiggle. The same error can hide very different wiggles. Raw price targets let them slip through at far strikes, where the curve has almost no room. Noise adds small fast wiggles, and bigger networks copy more of them. The fix: predict implied volatility, and add a penalty that checks the rules everywhere. A low average error does not tell you whether a pricer follows the rules.

## Slide 16: Why it matters and thank you (about 46 s, 100 words)

Why does it matter? Banks should test the rules before trusting a fast pricer. AI builders should predict implied volatility, watch out for noisy small datasets and add a rule penalty. And for machine learning in general: whenever outputs must obey rules, accuracy can hide rule-breaking. Our base paper is Horvath, Muguruza and Tomas, 2021, and the rules are from Carr and Madan, 2005. On AI use: we used Claude and ChatGPT for code, drafting and proofreading, and for brainstorming and finding papers, and we checked every number against our repository. Thank you, and we are happy to take questions.


**Total: 1382 words, about 10.6 minutes at 130 words a minute.**


## What changed from the 21-slide deck
| New slide | From old slide(s) |
|---|---|
| 4 | 4 and 5 (option and rules) |
| 5 | 6 and 7 (AI pricers and why) |
| 6 | 8 (Lipschitz) |
| 7 | 9 and 10 (how we tested) |
| 8 to 11 | 12 to 15 (findings) |
| 12 to 14 | 17 to 19 (fix, honest, demo) |
| 15 | 16 and 20 (the answer; the four Lipschitz explanations are now spoken) |
| 16 | 21 |
Dropped: old slide 11 (results divider). Slide 3 is unchanged apart from its slide-number references (now slides 4, 6, 12, 15).
