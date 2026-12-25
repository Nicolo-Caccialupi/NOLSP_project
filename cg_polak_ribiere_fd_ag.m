function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_polak_ribiere_fd_ag(x0, f, Hessf, h, alpha0, ...
    kmax, tolgrad, c1, rho, btmax)
% Polak-Ribiere with backtracking. Same iteration as cg_polak_ribiere.
% Only the gradient is approximated (_ag): the diagonal preconditioner Hessf
% is still the one passed in. CG has no _eg_aH / _ag_aH variant.
%
% h is the step of the gradient approximation.
% f must be the diagonal-Hessian assignment function with p = 0 (gamma = 1):
%   f(x) = sum_i i * (1 - cos(x_i) + sin(x_{i-1}) - sin(x_{i+1})),
% with x_0 = x_{n+1} = 0. Component i of the gradient depends only on x_i,
% so each partial is a central difference of that univariate piece.

gradf = @(x) fd_grad_diagonal(x, h);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_polak_ribiere(x0, f, gradf, Hessf, alpha0, kmax, tolgrad, c1, rho, btmax);
end

function g = fd_grad_diagonal(x, h)
% g_i = (phi_i(x_i + h) - phi_i(x_i - h)) / (2 h),
% where phi_i is the part of f that depends on x_i.
x = x(:);
g = (phi_diagonal(x + h) - phi_diagonal(x - h)) / (2 * h);
end

function p = phi_diagonal(t)
% Part of f that depends on each coordinate. Constants in x_i cancel in the difference.
n = numel(t);
k = (1:n)';
p = zeros(n, 1);
p(1:n-1) = k(1:n-1) .* (1 - cos(t(1:n-1))) + 2 * sin(t(1:n-1));
p(n) = k(n) * (1 - cos(t(n))) - (k(n) - 1) * sin(t(n));
end
