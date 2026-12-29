# FreshSense AI – ML-Based Fruit and Vegetable Quality Assessment

A web page that sorts fruits and vegetables into fresh and not fresh, using my trained SVM model.

## How to use it

1. Double-click `freshness_sorting_app.html` to open it in a browser. Nothing needs to be installed.
2. Choose how many test items to show: 100, 500, 1,000 or All.
3. Click **Load model and sort**.
4. Click any item to see its values and result.

## How it works

1. All fruits and vegetables start in one container.
2. The model checks each item.
3. Fresh fruits and fresh vegetables move to their own containers.
4. Items that are not fresh stay in the first container.

Turn on **Show model mistakes** to mark the items the model got wrong with a yellow box. The total score is always shown.

## How it uses the saved model

A browser cannot open a Python `.sav` file. So the values learned by the SVM were copied from `freshness_model.sav` into the page.

The SVM learned one **weight** for each feature, and one starting number called the **intercept**.

| Feature | Weight | Pushes towards |
|---|---|---|
| wrinkle_score | 0.7237 | Not fresh |
| dark_spot_pct | 0.1783 | Not fresh |
| mold_pct | 0.1335 | Not fresh |
| edge_smoothness | -7.0432 | Fresh |
| Smooth surface (1 or 0) | -0.0209 | Fresh |
| Wrinkled surface (1 or 0) | 0.3462 | Not fresh |

Intercept: **0.4678**

### Formula

```
score = intercept + (weight x value) for each feature

score = 0.4678
      + (0.7237 x wrinkle_score)
      + (0.1783 x dark_spot_pct)
      + (0.1335 x mold_pct)
      - (7.0432 x edge_smoothness)
      - (0.0209 x smooth)
      + (0.3462 x wrinkled)
```

- Score above 0: **Not fresh**
- Score of 0 or below: **Fresh**

### Example

A lemon with wrinkle score 1.5, dark spots 4%, mold 0%, edge smoothness 0.85 and a Smooth surface:

```
score = 0.4678 + (0.7237 x 1.5) + (0.1783 x 4) + (0.1335 x 0) - (7.0432 x 0.85) - (0.0209 x 1)
      = 0.4678 + 1.0856 + 0.7132 + 0 - 5.9867 - 0.0209
      = -3.74
```

The score is below 0, so the lemon is **Fresh**.

### Mold rule

If an item has any mold, it is always **Not fresh**. This rule was added separately from the model.

If the model is trained again, the values in the page must be updated.

## Features used

Wrinkle score, dark spots, mold, edge smoothness and surface texture.

Whether an item is a fruit or a vegetable comes from the data, not from the model.

## Result

The model is right on 1,335 of 1,451 test items: **92% accuracy**.
