function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_fletcher_reeves_fd_ag(x0, f, h, alpha0, ...
    kmax, tolgrad, c1, rho, btmax)
% Fletcher-Reeves with backtracking. Same iteration as cg_fletcher_reeves.
% The gradient is a central difference of f (non-diagonal Hessian function).
% This method does not use the Hessian, so there is no _eg_aH / _ag_aH
% variant: only _ag.
%
% h is the step of the gradient approximation.
% f must be the assignment function with non-diagonal Hessian,
%   f(x) = 1/2 * sum_i (x_i - x_{i+1}^2/10)^2, with x_{n+1} = x_1.
% Each partial uses only the two residuals that depend on x_i.

gradf = @(x) fd_grad_problem76(x, h);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_fletcher_reeves(x0, f, gradf, alpha0, kmax, tolgrad, c1, rho, btmax);
end

function g = fd_grad_problem76(x, h)
% g_i = (f(x + h e_i) - f(x - h e_i)) / (2 h).
% Moving x_i by ±h changes only r_i and r_{i-1}, so the other terms cancel.
x = x(:);
xnext = [x(2:end); x(1)];
xprev = [x(end); x(1:end-1)];
r = x - 0.1 * xnext.^2;
rprev = [r(end); r(1:end-1)];

df = 0.5 * (((r + h).^2 - (r - h).^2) + ...
    ((xprev - (x + h).^2 / 10).^2 - (xprev - (x - h).^2 / 10).^2));
g = df / (2 * h);
end
