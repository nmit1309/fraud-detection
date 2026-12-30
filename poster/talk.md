# Talk: Is Private Federated Fraud Detection Worth Joining?

About 7 minutes at a calm pace (roughly 900 words). Point to the poster block named in each heading. For 5 minutes, skip the parts marked *optional*; for 10 minutes, add the questions at the end.

## 1. The question (45 s) – title and top left

Every bank sees only its own card fraud. If banks trained a detector together, each would learn from the others' cases. Federated learning makes that possible without sharing transactions: each bank trains on its own data and sends only model weights.

But a real bank would ask three things. Is the shared model better than what I can build alone? Does it leak my customers' data? And, after all costs, is it worth joining? These questions are usually studied one at a time. We asked all three about the same models.

## 2. Setup (60 s) – Setup

We simulate five banks. The main dataset contains real European card transactions, and only 0.17 percent are fraud. We split it so that we can control how different the banks are. That is the parameter alpha. At alpha 100, in the top bars, the banks look alike. At alpha 0.1, in the bottom bars, one bank holds 93 percent of the legitimate transactions and another holds 67 percent of the frauds.

We measure quality with AUPRC, which suits rare events. Higher is better, and every model is scored on the same held-out test set.

## 3. Collaboration helps, with a caveat (75 s) – bottom left

First, no privacy protection. Over ten random seeds, the federated model beats the same network trained by each bank alone, at every level of skew, by about 0.05 to 0.06.

A bank would not have to use a neural network, though. XGBoost is a stronger model for this kind of data. Against XGBoost the gain is significant at two of the three levels. And here is the caveat: on the five new seeds alone it is not significant, and it does not appear on our second dataset. So we call this partial evidence.

*Optional:* Federating XGBoost itself works better than our neural network in every setting. But our version has no privacy guarantee, which is why the rest of the study uses the network.

## 4. The price of privacy (75 s) – top middle

Now we add differential privacy. Each bank clips and adds noise during training. Epsilon sets the strength: smaller means more protection.

Look at the orange curve, moderate skew. At epsilon 8 the shared model reaches 0.719. The local model, the dotted line, is at 0.716. That is a tie. At lower epsilon the shared model falls below it. With strong skew, the green curve, results are lower and jump between seeds.

So we found no finite epsilon at which joining is significantly better than training alone. We have five seeds here, so this does not prove that no gain exists.

## 5. What does it protect? (75 s) – bottom middle

We also attacked our own models. The attacker holds a transaction and asks: was this in the training data? 0.5 is guessing.

A simple attack finds nothing significant. If we had stopped there, we might have called the model safe. A stronger attack, LiRA, does find a leak: 0.590 on fraudulent transactions.

The private model lowers that to 0.531 for someone who sees only the final model. But the server sees every bank's update, and there we detect no change: 0.578 and 0.577. So we do not claim protection for fraudulent transactions against the server. That is where secure aggregation could help.

## 6. Would the banks stay? (75 s) – top right

Last question. We gave each bank a simple rule: if my gain does not cover my privacy cost, I leave. The others retrain, and we ask again.

Without differential privacy, once the maximum privacy cost is worth 0.1 AUPRC, nobody is left at any level of skew. With differential privacy and strong skew, the coalition falls apart even if privacy costs the banks nothing. The loss of quality is enough.

*Optional:* Could rewards fix this? Shapley values are the usual answer. Here they come out close to an equal split, because they mostly measure how good a bank is alone.

## 7. Take-away (45 s) – bottom right

Three things to remember. Collaboration helps, but compare it with your best own model. Test privacy against the attacker you really have, because a weak attack proves nothing. And do not assume that banks will volunteer: regulation, contracts or payments may have to supply the incentive.

The limits are important. The banks are simulated, the test set has 95 frauds, and the privacy cost is our assumption. Code, data splits and models are available. Thank you.

## Likely questions

- **Why not XGBoost throughout?** DP-SGD applies directly to a neural network. DP for federated trees is the next step we find most useful.
- **Epsilon 8 seems large. Is that private?** It is a weak formal guarantee, but it covers attacks we did not run. We tested down to 0.5, where the model no longer learns reliably.
- **Did you tune DP well enough?** We tuned it three times on separate seeds. The last version was more stable under strong skew but not significantly better in any setting.
- **Does it save money?** With real transaction amounts and an assumed cost of 2.50 per alert, we found no significant saving on the main dataset. On the second one, the federated network saved less than local XGBoost at two of three levels.
- **Did the noise cause the drop in attack success?** We cannot separate it. The two models also differ in optimiser and number of rounds.
