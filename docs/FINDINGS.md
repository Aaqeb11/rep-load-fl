# Findings so far (preliminary)

This page keeps what we have learned from the experiments, in simple words.

**Status on 1 January 2027:** finding 1 is traced but **not fixed yet**.
Finding 2 is fixed (PR #16).

1. [Why the model collapsed under the scaling attack](#1-why-the-model-collapsed-under-the-scaling-attack)
2. [Why the same seed gave different runs](#2-why-the-same-seed-gave-different-runs)

---

## 1. Why the model collapsed under the scaling attack

### What we saw

With seed 1, our method (reputation + load) collapsed under the scaling attack.
Macro-F1 fell to 0.002, while the other four seeds ended between 0.585 and 0.677.

We ran seed 1 again and also saved two more values for every node in every
round: its **direction** and its **effort**. It collapsed again:

| Round | 30 | 40 | 44 | 45 | 46 | 47 | 48 |
|---|---|---|---|---|---|---|---|
| Macro-F1 | 0.612 | 0.531 | 0.590 | 0.183 | 0.101 | 0.058 | **0.002** |

At round 48 the model's numbers became too big for the computer to store and
turned into NaN ("not a number"). A model full of NaN can never recover.

### The short answer

**The attackers' updates kept getting bigger, and our score never checks
whether an update is too big.**

### Think of pushing a car

The 10 picked nodes push a car. Honest nodes push it forward, and an attacker
pushes it the wrong way. Our score asks two questions about each push:

1. **Is it in the right direction?** (direction)
2. **Is it big enough?** (effort, which catches free-riders who barely push)

It never asks: **is it too big?**

### What the attackers did

| Round | Node | Rows | Direction | Effort (1 = normal size) | Score |
|---|---|---|---|---|---|
| 1 | 0 | 116,257 | −0.77 | 1.1 | 0.00 |
| 14 | 0 | 116,257 | −0.04 | 3.3 | 0.45 |
| 29 | 15 | 160,942 | 0.03 | 9.3 | 0.54 |
| 38 | 0 | 116,257 | 0.01 | 20 | 0.52 |
| 43 | 0 | 116,257 | −0.01 | 175 | 0.49 |
| 45 | 0 | 116,257 | 0.00 | **639** | **0.50** |

- **The data did not change.** A node keeps the same rows for all 100 rounds.
  Only the size of its change to the model grew.
- **The direction went to about 0.** The push was sideways: not clearly right
  and not clearly wrong. Our formula turns 0 into a score of 0.5.
- **The score stayed at about 0.5.** So the attacker's reputation stayed at
  about 0.45, above the 0.3 threshold, and it kept getting picked.

### Why a low weight was not enough

Reputation did lower the attacker's weight, but a small weight on a huge push
still wins. In round 45:

| | Weight in the model | Push size | Pull on the model |
|---|---|---|---|
| All honest nodes together | 85% | about 1 | about 1.1 |
| Node 0 (attacker) | 15% | 639 | **about 94** |

### Why did the pushes keep growing?

Our scaling attack uses s = −1. The attacker trains honestly, then sends the
opposite of what it learned, **at the same size**. It never makes its update
bigger on purpose.

One rule explains the growth: **the more wrong the model is, the bigger the
change training makes.**

Say the best value for one weight is 10, the model is at 9, and training always
moves it half of the way to 10:

| Time | Model | Training says | Attacker sends | Model after |
|---|---|---|---|---|
| 1 | 9.00 | +0.50 | −0.50 | 8.50 |
| 2 | 8.50 | +0.75 | −0.75 | 7.75 |
| 3 | 7.75 | +1.13 | −1.13 | 6.62 |
| 4 | 6.62 | +1.69 | −1.69 | 4.94 |

Each time the attacker moves the model further from 10, so the next training
step is bigger, and so is the next reversed step. An honest node does the
opposite: it moves the model closer to 10, so its steps get smaller.

In the real run this is slower, because honest nodes pull the model back. But
there are 4 attackers, and at least one was picked in 34 of the first 47
rounds. The honest nodes could only repair part of the damage in between.

### Which suspected cause was right?

| Suspected cause | What the trace shows |
|---|---|
| The effort term | **Yes, the main cause.** It only punishes updates that are too small. An update 639 times too big gets full marks. |
| Dividing by the median direction | **Only a small part.** After round 5, it raised an attacker's score by more than 0.1 in only 5 of 39 cases. |
| Unusual (non-IID) data | **Likely plays a part.** The attackers' direction was close to 0 (between −0.12 and 0.12) in 92% of those cases, and our formula gives that a 0.5. |

### It is not only our method

In seed 1, **every method that averages without trimming** broke in the same
way:

| Method (seed 1, scaling attack) | Round when the model broke |
|---|---|
| FedAvg | 24 |
| Load-only | 35 |
| Random picking + reputation weights | 40 |
| Reputation + load (ours) | 48 |
| Reputation + load picking, FedAvg weights | 49 |
| Reputation-only | 49 |
| Reputation + load + row cap | 63 |
| Trimmed mean, Krum, load-only + trimmed mean | **Never** |

- Reputation seems to slow the attack down, but it does not stop it.
- The row cap did not help enough, because it limits the number of rows and
  not the size of the update.
- Trimmed mean and Krum survive because they throw away the extreme values.

### What we plan to do

1. **Score:** lower the score when an update is more than 2 times the normal
   size.
2. **Combining:** shrink oversized updates to the normal size first.
3. **Safety check:** never accept an update that contains NaN.

We replayed step 1 on the saved scores of this run (from round 10 on):

| Reputation below 0.3 | Today | With the size limit |
|---|---|---|
| Attackers | 8% | **92%** |
| Honest nodes | 0.9% | 1.2% |

About 91% of the honest updates are already below 2 times the normal size, so
they would not be affected.

### What we don't know yet

- **The fix has not been tested in a real run.** The table above only replays
  old scores, with the same nodes picked.
- **Direction and effort were saved for one run only** (seed 1).
- **Why seed 4 survived.** Its attackers hold even more data (40% of all rows,
  against 24% in seed 1), but it did not collapse.
- **Whether 2 is the best limit.** It is our choice and needs a sensitivity
  test.
- **An attacker that knows the limit** could stay just below 2. This belongs to
  the stronger attacks we still have to test.

---

## 2. Why the same seed gave different runs

### What we saw

A seed should make a run repeatable. But when we ran seed 1 again, different
nodes were picked, even though nothing in the settings had changed.

### Why it happened

The seed picks **positions** in a list, for example "the 1st and the 3rd". So
the list must always be in the same order.

We sorted the list by **Flower's node ID**, and Flower gives every node a new
random ID in each run:

| | List after sorting by Flower's ID | 1st and 3rd |
|---|---|---|
| Run 1 | node 4, node 0, node 2 | nodes 4 and 2 |
| Run 2 | node 2, node 4, node 0 | nodes 2 and 0 |

The positions are the same, but the nodes are not. It is like picking "the 1st
and 3rd name" from a list that someone shuffles every time.

### How we fixed it

Each node also has a **partition number** (0 to 19), which says which part of
the data it holds. It never changes. The fix has three parts:

1. **Sort the nodes by partition number** before picking. The same position now
   always means the same node.
2. **Set the shuffling of the rows from the seed.** Each node mixes its rows
   before training, and this was random in every run. It now depends on the
   seed, the round and the partition number.
3. **Add up the updates in a fixed order.** Computers round after every step,
   so the order can change the last digits: `(0.1 + 0.2) + 0.3` gives
   `0.6000000000000001`, but `0.1 + (0.2 + 0.3)` gives `0.6`. Over many rounds
   these small differences grow.

We tested it by running the same settings twice (small test, 8 nodes, 6 rounds):

| Version | Same nodes picked | Same results |
|---|---|---|
| Before | 0 of 6 rounds | 0 of 6 |
| Sorting by partition number only | 6 of 6 | 0 of 6 |
| All three parts | **6 of 6** | **6 of 6** |

### What it means for the older results

- **They are still valid.** The seed always fixed how the data is split and
  which nodes are attackers. Only the picking and the shuffling changed.
- **They cannot be repeated exactly.** New runs will give slightly different
  numbers.
- **New comparisons are fairer.** With the same seed, methods that pick at
  random (such as trimmed mean and Krum) now get exactly the same nodes.
- **The seed 1 collapse was not bad luck.** It happened in both runs, although
  different nodes were picked.
