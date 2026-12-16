function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    diagonal_modified_newton_fd_eg_aH(x0, f, gradf, h_hess, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
% Diagonal modified Newton. Same iteration as diagonal_modified_newton.
% Exact gradient, approximated diagonal Hessian (_eg_aH).
%
% h_hess is the forward-difference step. Because each gradient component
% depends only on its own variable, one perturbation of the whole vector
% returns every diagonal entry:
%   d_i = (gradf(x + h_hess*ones)_i - gradf(x)_i) / h_hess.

Hessf = @(x) fd_hess_diagonal_from_grad(x, gradf, h_hess);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    diagonal_modified_newton(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax);
end

function d = fd_hess_diagonal_from_grad(x, gradf, h)
x = x(:);
g0 = gradf(x);
gp = gradf(x + h);
d = (gp(:) - g0(:)) / h;
end
