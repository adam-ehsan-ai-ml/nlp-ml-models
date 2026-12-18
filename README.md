# NLP and ML Models

Before I worked on generative systems, I spent a lot of time on a more old-fashioned problem: reading text at scale and sorting it correctly. Classification sounds simple until the labels are fuzzy, the classes are imbalanced, and the cost of a wrong answer depends on which way you got it wrong.

This repo sums up the modeling work I have done with PyTorch, TensorFlow, and scikit-learn, and how I took an NLP classification model from an F1 of 0.79 to 0.91.

## The result

- **Starting point:** F1 0.79 with a solid but basic baseline
- **Final model:** F1 0.91 after the improvements below
- **How I judged it:** held-out evaluation with per-class precision and recall, not just a single headline number, so I could see where the remaining errors actually lived

## What I built

- **Strong baselines first with scikit-learn.** TF-IDF features with logistic regression and gradient-boosted models gave me a fast, honest baseline and a sanity check for everything fancier that followed.
- **Deep learning models in PyTorch and TensorFlow.** Fine-tuned transformer-style encoders for text classification where context mattered more than keywords, with careful handling of class imbalance through sampling and loss weighting.
- **A clean data pipeline.** Deduplication, label consistency checks, and leakage-safe train/validation/test splits. A surprising share of the F1 gain came from fixing label noise, not from the model.
- **Error analysis as a habit.** I read misclassified examples every iteration. They told me whether I had a data problem, a label-definition problem, or a genuine modeling problem - three very different fixes.
- **Threshold tuning per class.** Instead of accepting default decision thresholds, I tuned them against the real cost of false positives versus false negatives for each category.

## Where the improvement came from

1. Cleaning and relabeling inconsistent training examples.
2. Handling class imbalance so minority classes stopped being ignored.
3. Moving from keyword features to contextual representations for ambiguous text.
4. Tuning decision thresholds per class instead of one global cutoff.
5. Regularization and early stopping based on validation F1, to keep gains real rather than memorized.

## Stack

- **Deep learning:** PyTorch, TensorFlow
- **Classical ML:** scikit-learn
- **NLP:** text preprocessing, TF-IDF, embeddings, transformer fine-tuning
- **Evaluation:** precision, recall, F1, confusion matrices, per-class error analysis
- **Language:** Python

## What I learned

- A baseline you trust is worth more than a complex model you do not. The scikit-learn baseline kept me honest through the whole project.
- Label quality beats model size. Fixing inconsistent labels moved F1 more than any architecture change.
- Accuracy hides the interesting failures. Per-class F1 and reading actual errors is where the progress was.
- The right threshold is a business decision wearing a technical costume. It depends on what a mistake costs.

## Background

This modeling work sits alongside the 8-12 enterprise AI/ML solutions I have delivered for 1,500+ users, leading teams of 6-8 engineers. Client data and code are not included here.

## Contact

Adam Ehsan - Sacramento, CA (remote, US)
LinkedIn: https://www.linkedin.com/in/adam-ehsan-840914451
Email: adamehsan62@gmail.com
