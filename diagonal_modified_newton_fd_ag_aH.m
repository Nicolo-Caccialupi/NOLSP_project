function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    diagonal_modified_newton_fd_ag_aH(x0, f, h_grad, h_hess, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
% Diagonal modified Newton. Same iteration as diagonal_modified_newton.
% Approximated gradient and approximated diagonal Hessian (_ag_aH), both from f.
% The Hessian is a second difference of f, not a difference of the approximate gradient.
%
% h_grad : central-difference step for the gradient.
% h_hess : step of (f(x+h e_i) - 2 f(x) + f(x-h e_i)) / h^2.
% f must be the diagonal-Hessian assignment function with p = 0 (gamma = 1),
%   f(x) = sum_i i * (1 - cos(x_i) + sin(x_{i-1}) - sin(x_{i+1})),
% with x_0 = x_{n+1} = 0. Component i depends on x_i only through a univariate piece.

gradf = @(x) fd_grad_diagonal(x, h_grad);
Hessf = @(x) fd_hess_diagonal_from_f(x, h_hess);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    diagonal_modified_newton(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax);
end

function g = fd_grad_diagonal(x, h)
% g_i = (phi_i(x_i + h) - phi_i(x_i - h)) / (2 h).
x = x(:);
g = (phi_diagonal(x + h) - phi_diagonal(x - h)) / (2 * h);
end

function d = fd_hess_diagonal_from_f(x, h)
x = x(:);
d = (phi_diagonal(x + h) - 2 * phi_diagonal(x) + phi_diagonal(x - h)) / h^2;
end

function p = phi_diagonal(t)
% Part of f that depends on each coordinate. Constants in x_i cancel in the differences.
n = numel(t);
k = (1:n)';
p = zeros(n, 1);
p(1:n-1) = k(1:n-1) .* (1 - cos(t(1:n-1))) + 2 * sin(t(1:n-1));
p(n) = k(n) * (1 - cos(t(n))) - (k(n) - 1) * sin(t(n));
end
