---
layout: post
title:  "Leetcode 1515. Best Position for a Service Centre"
date:   2021-01-13 18:00:00 +0100
categories: leetcode
tags: [leetcode, search]
comments: true
---
A delivery company wants to build a new service centre in a new city. The company knows the positions of all the customers in this city on a 2D-Map and wants to build the new `centre` in a position such that the sum of the euclidean distances to all customers is minimum.

Given an array positions where `positions[i] = [xi, yi]` is the position of the ith customer on the map, return the minimum sum of the euclidean distances to all customers.

In other words, you need to choose the position of the service centre `[xcentre, ycentre]` such that the following formula is minimized:
\begin{equation}
\sum_{i=0}^{n-1} \sqrt{\left(x_{\text {centre }}-x_{i}\right)^{2}+\left(y_{\text {centre }}-y_{i}\right)^{2}}
\end{equation}
Answers within 10^-5 of the actual value will be accepted.          
Constraints:   
* 1 <= positions.length <= 50
* positions[i].length == 2
* 0 <= positions[i][0], positions[i][1] <= 100

## Solution
Idea: Gradient descent + learning rate control     
The objective function is convex, [Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent) is able to find the global minimum, so we only need to figure out the length to go forward along the gradient.     
We could use [Armijo–Goldstein condition](https://en.wikipedia.org/wiki/Backtracking_line_search), but a simpler one is to check if the next position defined by `nx = x - dx * step; ny = y - dy * step;`  could be better. If not, we reduce the `step` by 2 (or any other factor). `step` is the upper bound of the distance between minimum and current position `[x, y]`. 

```c++
// Created by Wenjun 
// 12ms 
class Solution {
public:
    double getMinDistSum(vector<vector<int>>& position) {
        int n = position.size();
        double precision=1e-6, eps = 1e-20;

        auto diff_dx = [&](double x, double y){
            double dx = 0;
            for (int i = 0; i < n; i++){
                dx += (x - position[i][0]) / sqrt(pow(x - position[i][0], 2) + pow(y - position[i][1], 2) + eps);
            }
            return dx;
        }; 
    
        auto diff_dy = [&](double x, double y){
            double dy = 0;
            for (int i = 0; i < n; i++){
                dy += (y - position[i][1]) / sqrt(pow(x - position[i][0], 2) + pow(y - position[i][1], 2) + eps);
            }
            return dy;
        }; 
        
        auto obj_f = [&](double x, double y){
            double dist = 0; 
            for (int i = 0; i < n; i++){
                dist += sqrt(pow(x - position[i][0], 2) + pow(y - position[i][1], 2)); 
            }
            return dist; 
        }; 
        
        double x = 0, y = 0, nx = 0, ny = 0, step = 1.0; 
        while (step >= eps){
            // direction to reduce the objective 
            double dx = diff_dx(x, y), dy = diff_dy(x, y); 
            nx = x - dx * step;
            ny = y - dy * step;
            if (obj_f(nx, ny) < obj_f(x, y)){
                x = nx; 
                y = ny;
            }else{
                step *= 0.5;
            }
        }
        return obj_f(x, y); 
    }
};

```

