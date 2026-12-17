%% POLAK-RIBIERE, DIFFERENZE FINITE (2.1, punto 4)
% Stessi parametri di es2_1.m, sulla funzione a Hessiana diagonale.
% Il precondizionatore è la diagonale approssimata:
%   gradiente esatto  -> differenza in avanti del gradiente esatto;
%   gradiente approssimato -> differenza seconda di f, non del gradiente approssimato.
clear;
%clc;
fprintf("Polak-Ribiere, finite differences (diagonal Hessian)\n");

ns = [2, 1e3, 1e5];
hs = [1e-12, 1e-8, 1e-4];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.7;
btmax = 50;

for j = 1:length(ns)
    n = ns(j);
    x0 = ones(n, 1);
    i = (1:n)';
    gamma = 1;
    f = @(x) sum(i .* (1 - cos(x) + gamma * sin([0; x(1:end-1)]) - gamma * sin([x(2:end); 0])));
    gradf = @(x) [ i(1:end-1) .* sin(x(1:end-1)) + 2 * cos(x(1:end-1)); ...
                   i(end)     .* sin(x(end))     - (i(end) - 1) * cos(x(end)) ];

    for t = 1:length(hs)
        h_hess = hs(t);
        Hessf = @(x) fd_hess_diagonal_from_grad(x, gradf, h_hess);
        tic;
        [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = cg_polak_ribiere( ...
            x0, f, gradf, Hessf, alpha0, kmax, tolgrad, c1, rho, btmax);
        tempo = toc;
        fprintf("eg_aH | h_Hess = %.0e | n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | %s | rate = %.3e | %.3f s\n", ...
            h_hess, n, k, fk, gradfk_norm, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
            last_grad_ratio(gradfseq), tempo);
    end

    for tg = 1:length(hs)
        h_grad = hs(tg);
        for th = 1:length(hs)
            h_hess = hs(th);
            Hessf = @(x) fd_hess_diagonal_from_f(x, h_hess);
            tic;
            [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = cg_polak_ribiere_fd_ag( ...
                x0, f, Hessf, h_grad, alpha0, kmax, tolgrad, c1, rho, btmax);
            tempo = toc;
            fprintf("ag_aH | h_grad = %.0e | h_Hess = %.0e | n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | %s | rate = %.3e | %.3f s\n", ...
                h_grad, h_hess, n, k, fk, gradfk_norm, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
                last_grad_ratio(gradfseq), tempo);
        end
    end
end

function d = fd_hess_diagonal_from_grad(x, gradf, h)
x = x(:);
g0 = gradf(x);
gp = gradf(x + h);
d = (gp(:) - g0(:)) / h;
end

function d = fd_hess_diagonal_from_f(x, h)
x = x(:);
d = (phi_diagonal(x + h) - 2 * phi_diagonal(x) + phi_diagonal(x - h)) / h^2;
end

function p = phi_diagonal(t)
n = numel(t);
k = (1:n)';
p = zeros(n, 1);
p(1:n-1) = k(1:n-1) .* (1 - cos(t(1:n-1))) + 2 * sin(t(1:n-1));
p(n) = k(n) * (1 - cos(t(n))) - (k(n) - 1) * sin(t(n));
end

function rate = last_grad_ratio(gradfseq)
if numel(gradfseq) >= 2 && gradfseq(end - 1) > 0
    rate = gradfseq(end) / gradfseq(end - 1);
else
    rate = NaN;
end
end

function result = stop_reason(gradfk_norm, k, kmax, tolgrad)
if gradfk_norm < tolgrad
    result = "minimum";
elseif k >= kmax
    result = "max iters";
else
    result = "stopped early";
end
end
