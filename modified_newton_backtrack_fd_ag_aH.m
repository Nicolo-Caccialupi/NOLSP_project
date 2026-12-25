function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    modified_newton_backtrack_fd_ag_aH(x0, f, h_grad, h_hess, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
% Modified Newton with backtracking. Same iteration as modified_newton_backtrack.
% Approximated gradient and approximated Hessian (_ag_aH), both from f.
% The Hessian is not obtained by differentiating the approximate gradient.
%
% h_grad  : central-difference step for the gradient.
% h_hess  : step for the second differences (diagonal uses ±h_hess).
% f must be the assignment function with non-diagonal Hessian,
%   f(x) = 1/2 * sum_i (x_i - x_{i+1}^2/10)^2, with x_{n+1} = x_1.

gradf = @(x) fd_grad_problem76(x, h_grad);
Hessf = @(x) fd_hess_problem76_from_f(x, h_hess);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    modified_newton_backtrack(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax);
end

function g = fd_grad_problem76(x, h)
% g_i = (f(x + h e_i) - f(x - h e_i)) / (2 h). Only r_i and r_{i-1} change.
x = x(:);
xnext = [x(2:end); x(1)];
xprev = [x(end); x(1:end-1)];
r = x - 0.1 * xnext.^2;
rprev = [r(end); r(1:end-1)];

df = 0.5 * (((r + h).^2 - (r - h).^2) + ...
    ((xprev - (x + h).^2 / 10).^2 - (xprev - (x - h).^2 / 10).^2));
g = df / (2 * h);
end

function H = fd_hess_problem76_from_f(x, h)
% Second differences of f on the cyclic tridiagonal pattern.
%   H_ii     = (f(x+h e_i) - 2 f(x) + f(x-h e_i)) / h^2
%   H_i,i+1  = (f(x+h e_i+h e_{i+1}) - f(x+h e_i) - f(x+h e_{i+1}) + f(x)) / h^2
% Only the residuals touched by those variables are recomputed.
x = x(:);
n = numel(x);
% For n = 2 every residual depends on both variables, so the band formula
% (which treats x_{i+2} as unperturbed) does not apply.
if n == 2
    floc = @(a, b) 0.5 * ( ((x(1) + a) - (x(2) + b)^2 / 10)^2 ...
                         + ((x(2) + b) - (x(1) + a)^2 / 10)^2 );
    f00 = floc(0, 0);
    H = zeros(2);
    H(1, 1) = (floc(h, 0) - 2 * f00 + floc(-h, 0)) / h^2;
    H(2, 2) = (floc(0, h) - 2 * f00 + floc(0, -h)) / h^2;
    H(1, 2) = (floc(h, h) - floc(h, 0) - floc(0, h) + f00) / h^2;
    H(2, 1) = H(1, 2);
    H = sparse(H);
    return
end
xnext = [x(2:end); x(1)];
xprev = [x(end); x(1:end-1)];
xnext2 = [xnext(2:end); xnext(1)];
r = x - 0.1 * xnext.^2;
rprev = [r(end); r(1:end-1)];

r_plus = r + h;
r_minus = r - h;
rprev_plus = xprev - (x + h).^2 / 10;
rprev_minus = xprev - (x - h).^2 / 10;
d2 = 0.5 * ((r_plus.^2 + rprev_plus.^2) + (r_minus.^2 + rprev_minus.^2) ...
    - 2 * (r.^2 + rprev.^2));
Hdiag = d2 / h^2;

% Sum of squares of the three residuals affected by (x_i, x_{i+1}).
sq = @(a, b) (xprev - (x + a).^2 / 10).^2 ...
    + ((x + a) - (xnext + b).^2 / 10).^2 ...
    + ((xnext + b) - 0.1 * xnext2.^2).^2;
Hij = 0.5 * (sq(h, h) - sq(h, 0) - sq(0, h) + sq(0, 0)) / h^2;

H = sparse(1:n, 1:n, Hdiag, n, n);
ip1 = [2:n, 1];
H = H + sparse(1:n, ip1, Hij, n, n);
H = H + sparse(ip1, 1:n, Hij, n, n);
H = (H + H') / 2;
end
