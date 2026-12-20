# Use of the largest C in the grid

The classifier's C is chosen among 0.01, 0.1, 1 and 10. The largest value, C = 10, was selected in 76% of the 3,300 evaluations,
which suggests that some conditions would prefer weaker regularization than the grid allows.

`c_grid_edge.pdf` shows the share of folds selecting C = 10 by method and level. It is highest for feature selection and the
Gaussian projection (90 to 98%), close to the original embedding for PCA (87 to 89%, against 87%), and lower for PLS (59 to 61%)
and Supervised UMAP (25 to 35%).

The limit therefore does not affect all methods equally, and part of the loss of feature selection may come from regularization.
The effect on the final results was not measured; a small diagnostic on validation data is in
[Limitations](../../docs/limitations.md).
