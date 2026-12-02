# Original thesis results (as reported)

These numbers are quotations. They were **not measured on FruitNet**, and this repository does not treat them as the accuracy of the Python models.

The thesis chapters do not share one reconciled accuracy. Chapter tables, Chapter V prose, and the 2021 paper disagree with each other. Each figure below is copied from the notes taken on the January 2022 Word chapters and on the published paper, with the citation that belongs to it. Nothing here is an average invented to make them match.

Work: Y. Dileepsean, *Development of Computer Vision Classification System for Fruits*, Ph.D. thesis, Acharya N.G. Ranga Agricultural University, 2022. Chairperson Dr. D. D. Smith. Final viva-voce 9 May 2022. The comparison tables are Chapter IV §4.6 of the January 2022 final-submission chapters (the Word files have no stable PDF page numbers, so the citation is by table).

Published paper: Sean, Y. D., Smith, D. D., Bitra, V. S. P., Bera, V., & Umar, S. N. (2021). Development of Computer Vision System for Fruits. *Current Journal of Applied Science and Technology, 40*(36), 1–11. Article no. CJAST.78060. DOI: [10.9734/cjast/2021/v40i3631576](https://doi.org/10.9734/cjast/2021/v40i3631576).

## Table 4.17 — comparison of classifiers based on colour

Chapter IV §4.6. Accuracy of the mature-versus-immature task, as printed.

| Classifiers | Accuracy (In %) |
|---|---:|
| KNN | 91 |
| Decision Tree | 93.5 |
| Random forest | 95.1 |
| ANN | 95.8 |
| SVM | 96.8 |

Source: thesis Table 4.17, “Comparision of classifiers based on color”.

## Table 4.18 — comparison printed under the defect section

The printed caption is again “Comparision of classifiers based on color”, but the table sits under §4.6.2 Comparison Classifiers Based on Defect, and the following figure is captioned as a defect comparison. The printed accuracy column is:

| Classifiers | Accuracy (In %) |
|---|---:|
| KNN | 93 |
| Decision Tree | 94.5 |
| Random forest | 95.2 |
| ANN | 96.5 |
| SVM | 97.5 |

Source: thesis Table 4.18, read with §4.6.2. In that section’s prose, KNN is also described as “an accuracy of 94.0 percentage”, which is not the 93 printed in the table. Decision tree 94.5, random forest 95.2, ANN 96.5, and SVM “a maximum accuracy of 97.5” match the table.

On these two tables the best classifier is SVM: 96.8% on colour, 97.5% on defect.

## Published paper — ANN, 95.6%

The 2021 paper does not print Tables 4.17 or 4.18, and it does not report SVM as the winner.

- Abstract and page 1: “found out that the ANN based fruit detection performs better. The overall accuracy obtained by the ANN model for the dataset is 95.6%.”
- Table 3 (page 9), “Comparison of different Methods”: “Our method”, scenario Webcam, time 50, **Accuracy % 95.6**.
- Page 1 and Table 2 (page 8): response time 50 seconds per fruit (rotation 42 s, tilting 3 s, open/close 5 s).

Source: Sean et al., *Current Journal of Applied Science and Technology* 40(36), DOI 10.9734/cjast/2021/v40i3631576.

## Other thesis prose, not reconciled

Chapter V gives per-fruit percentages that do not all match Tables 4.17 and 4.18. They are quoted so a reader does not “correct” them into one official score.

Colour (mature vs immature), Chapter V:

- KNN per fruit: Guava 87, Lemon 89.3, Orange 84.1, Apple 84, Pomegranate 81.2. “The average overall accuracy obtained by the system is 86.3%.” “F1-score results are 89%.”
- Decision tree averages: accuracy 87.0, sensitivity 85.2, specificity 88.6, F1 88.8.
- Random forest per fruit, in the order the chapter gives “all the fruits”: 91.3, 92.9, 88.6, 90, 87.5. Averages 89.8, 90.5, 88.7, 89.5.
- ANN per fruit: Guava 93.5, Lemon 94.6, Orange 90.9, Apple 92, Pomegranate 90.6. Averages 92.1, 91.1, 92.7, 93.3.
- SVM per fruit: Pomegranate 96.9, Guava 95.7, Lemon 96.4, Orange 93.2, Apple 94. The same paragraph also says “The designed system obtained an accuracy of 96, 95.5 % for apple and orange, respectively,” which conflicts with 94 and 93.2 in the sentence before it.

Defect (good vs defect), Chapter V:

- SVM per fruit: Guava 97.2, Lemon 97.7, Orange 95.5, Apple 96.1, Pomegranate 95.7. “The system's overall accuracy, sensitivity, specificity, and F1scoe are 96.4, 97.3, 94.5 and 97.2.”
- ANN per fruit: Guava 95.8, Lemon 95.5, Orange 92.4, Apple 93.4, Pomegranate 91.3. Averages 93.4, 94.9, 90.6, 95.3.
- The KNN defect paragraph is not internally consistent (it lists both “90.1, 92, 86.4, 88.2 and 91.3” and, later, “78.2 for orange and 70.4 for pomegranate”). It is left as written in the chapter.

Chapter IV SVM defect AUCs, as written: “The total overall AUC got by the system for lemon is 97.8. For Guava , apple, orange , pomegranate fruit is 96.4, 97.2, 96.3 , 95.9.”

The ROC drawings from those chapters are included only as thesis figures:

![Thesis SVM colour ROC, ripe versus unripe](figures/08_fig4-26_svm_color_roc_ripe_vs_unripe.png)

*Thesis Figure 4.26. SVM colour ROC (ripe versus unripe). Not a FruitNet curve. These figures were not measured on FruitNet.*

![Thesis SVM defect ROC](figures/09_fig4-36_svm_defect_roc.png)

*Thesis Figure 4.36. SVM defect ROC. Not a FruitNet curve.*
