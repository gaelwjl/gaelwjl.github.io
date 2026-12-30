---
layout: post
title:  "The Geometric Median: Gradient Descent and Weiszfeld's Algorithm"
date:   2021-01-13 18:00:00 +0100
last-updated: 2026-12-30
categories: [algorithms]
tags: [leetcode, optimization]
comments: true
---

Where should we build a service centre so that the total distance to all customers is as small as possible? This is [LeetCode 1515](https://leetcode.com/problems/best-position-for-a-service-centre/), and also a classical problem: the answer is called the *geometric median*. It has no closed formula in general, but it can be solved in a few lines with gradient descent, or with an algorithm from 1937 that needs no step size.

## The problem

Given customers $$p_1, \ldots, p_n$$ in the plane, we want the smallest value of

$$
f(x) = \sum_{i=1}^{n} \lVert x - p_i \rVert
$$

LeetCode has at most 50 customers, with integer coordinates between 0 and 100, and accepts an error of $$10^{-5}$$.

A tempting answer is the mean of the customers, but the mean minimizes the sum of the *squared* distances, so one distant customer pulls it far away. Take four customers on the corners of a small square, $$(0,0)$$, $$(0,10)$$, $$(10,0)$$, $$(10,10)$$, and a fifth at $$(100,100)$$. The mean is $$(24,24)$$, with a total distance of 216.79. The best position is about $$(7.9, 7.9)$$, still inside the square, with a total of 160.74.

## Two properties of the objective

**It is convex.** Each distance $$\lVert x - p_i \rVert$$ is a convex function of $$x$$, and so is their sum. Every local minimum is therefore a global one, and going downhill is a sound strategy.

**It is not differentiable everywhere.** Away from the customers, the gradient is a sum of unit vectors:

$$
\nabla f(x) = \sum_{i=1}^{n} \frac{x - p_i}{\lVert x - p_i \rVert}
$$

Each customer pulls with the same strength, whatever its distance, which is why the distant customer matters so little above. At a customer, however, one of the terms becomes $$0/0$$: the function has a kink there, like $$\lvert x \rvert$$ at 0.

This is not a rare corner case, because the optimum itself can be a customer. A customer $$p_k$$ is optimal exactly when the pull of the others is too weak to leave it:

$$
\Big\lVert \sum_{i \neq k} \frac{p_k - p_i}{\lVert p_k - p_i \rVert} \Big\rVert \le 1
$$

(If several customers share the position $$p_k$$, leave them all out of the sum and replace 1 by their number.)

## Gradient descent

We start at the mean and move against the gradient. If the new position is better we keep it, otherwise we halve the step:

```c++
double cost(const vector<vector<int>>& p, double x, double y) {
    double sum = 0;
    for (auto& q : p) sum += hypot(x - q[0], y - q[1]);
    return sum;
}

double gradientDescent(const vector<vector<int>>& p) {
    double x = 0, y = 0;
    for (auto& q : p) { x += q[0]; y += q[1]; }
    x /= p.size(); y /= p.size();                 // start at the mean
    double best = cost(p, x, y), step = 1.0;
    while (step > 1e-10) {
        double gx = 0, gy = 0;                    // sum of unit vectors
        for (auto& q : p) {
            double d = hypot(x - q[0], y - q[1]);
            if (d < 1e-12) continue;              // no gradient at a customer
            gx += (x - q[0]) / d;
            gy += (y - q[1]) / d;
        }
        double nx = x - step * gx, ny = y - step * gy, c = cost(p, nx, ny);
        if (c < best) { x = nx; y = ny; best = c; }
        else step *= 0.5;                         // overshot: shorten the step
    }
    return best;
}
```

The displacement is `step` times the length of the gradient. `step` alone says nothing about the distance left to the minimum; it only gets smaller each time we overshoot.

Accepting any improvement is simpler than the [Armijo condition](https://en.wikipedia.org/wiki/Backtracking_line_search), which asks for a *sufficient* decrease, but it gives no convergence guarantee, especially near a kink. So we should check it in practice, which we do below.

## Weiszfeld's algorithm

Setting the gradient to zero and isolating $$x$$ gives

$$
x = \frac{\sum_i p_i / \lVert x - p_i \rVert}{\sum_i 1 / \lVert x - p_i \rVert}
$$

This is a weighted mean of the customers, where the near ones count more. The weights depend on $$x$$, so it is not a solution yet, but we can iterate: compute the weights at the current position, move to the weighted mean, repeat. This is Weiszfeld's algorithm. It is in fact gradient descent with an automatic step size, $$1 / \sum_i \lVert x - p_i \rVert^{-1}$$.

The original version divides by zero when it lands on a customer. Vardi and Zhang fixed it in 2000: leave out the customers at the current position, stop if the pull of the others is too weak (the test above), and otherwise make a shorter move.

```c++
double weiszfeld(const vector<vector<int>>& p) {
    double x = 0, y = 0;
    for (auto& q : p) { x += q[0]; y += q[1]; }
    x /= p.size(); y /= p.size();                 // start at the mean
    for (int iter = 0; iter < 10000; iter++) {
        double w = 0, tx = 0, ty = 0;
        int here = 0;                             // customers at the current position
        for (auto& q : p) {
            double d = hypot(x - q[0], y - q[1]);
            if (d < 1e-12) { here++; continue; }
            w += 1 / d; tx += q[0] / d; ty += q[1] / d;
        }
        if (w == 0) break;                        // every customer is here
        tx /= w; ty /= w;
        double pull = w * hypot(tx - x, ty - y);  // length of the sum of unit vectors
        if (pull <= here) break;                  // this customer is the optimum
        double keep = here / pull;                // 0 unless we stand on a customer
        double nx = (1 - keep) * tx + keep * x, ny = (1 - keep) * ty + keep * y;
        double moved = hypot(nx - x, ny - y);
        x = nx; y = ny;
        if (moved < 1e-9) break;
    }
    return cost(p, x, y);
}
```

For LeetCode, `getMinDistSum` only has to return `weiszfeld(positions)`.

## Comparison

I ran both on 2,000 random instances for each $$n$$, with integer coordinates between 0 and 100 as in the problem, and counted the iterations needed to get within $$10^{-5}$$ of the optimum. The reference value comes from testing every customer with the condition above, then using Newton's method.

| Customers | Optimum is a customer | Gradient descent, median | Weiszfeld, median | Gradient descent, worst | Weiszfeld, worst |
|---:|---:|---:|---:|---:|---:|
| 3 | 41.5% | 83 | 17 | 689 | 1226 |
| 5 | 22.9% | 78 | 19 | 1371 | 2433 |
| 10 | 11.2% | 41 | 15 | 353 | 682 |
| 50 | 2.5% | 5 | 11 | 648 | 245 |

- **Both solve the problem.** Run until they stop by themselves, their error never exceeded $$3 \times 10^{-7}$$ on these 8,000 instances.
- **Weiszfeld is usually faster with few customers**, and has no step size to choose. With 50 customers the mean is already a good start, and gradient descent needs fewer iterations.
- **The median hides a long tail.** Both can need hundreds of iterations, or more, on an unlucky instance. With 3, 5 and 10 customers, the worst instance of each algorithm is one whose optimum is a customer, right at the kink.

## References

- E. Weiszfeld, *Sur le point pour lequel la somme des distances de n points donnés est minimum*, Tohoku Mathematical Journal 43, 355–386, 1937.
- Y. Vardi and C.-H. Zhang, *The multivariate L1-median and associated data depth*, PNAS 97(4), 1423–1426, 2000.
