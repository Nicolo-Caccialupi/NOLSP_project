%% NEWTON MODIFICATO, DIFFERENZE FINITE (1.2, punto 4)
% Funzione a Hessiana non diagonale. Due casi: gradiente esatto e Hessiana
% approssimata; gradiente e Hessiana entrambi approssimati.
% Gradiente centrato; Hessiana dal gradiente esatto con differenza in avanti
% e coloring; Hessiana da f con le formule della Proposizione 5.2.
% Passi scelti tra quelli del PDF. Parametri uguali a es1_2.m.
clear;
%clc;
fprintf("Modified Newton, finite differences (non-diag. Hessian)\n");

ns = [2, 1e3, 1e5];
h_hess_eg = [1e-4, 1e-12, 1e-12];
h_grad_ag = [1e-8, 1e-12, 1e-12];
h_hess_ag = [1e-8, 1e-4, 1e-8];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.5;
btmax = 50;
beta = 1e-3;
cholmax = 50;

for i = 1:length(ns)
    n = ns(i);
    x0 = 2 * ones(n, 1);
    f = @(x) 0.5 * sum((x - 0.1 * ([x(2:end); x(1)].^2)).^2);
    gradf = @(x) (x(:) - ([x(2:end); x(1)].^2) / 10) - (x(:) / 5) .* ([x(end); x(1:end-1)] - (x.^2) / 10);

    tic;
    [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = ...
        modified_newton_backtrack_fd_eg_aH(x0, f, gradf, h_hess_eg(i), alpha0, ...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;
    fprintf("n = %-6d | grad = true | h_grad = - | Hess = FD | h_Hess = %.0e | grad.norm = %.3e | iters = %-4d | max.iters = %d | %s | rate = %.3e | f(xk) = %.3e | %.3f s\n", ...
        n, h_hess_eg(i), gradfk_norm, k, kmax, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
        last_grad_ratio(gradfseq), fk, tempo);

    tic;
    [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = ...
        modified_newton_backtrack_fd_ag_aH(x0, f, h_grad_ag(i), h_hess_ag(i), alpha0, ...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;
    fprintf("n = %-6d | grad = FD | h_grad = %.0e | Hess = FD | h_Hess = %.0e | grad.norm = %.3e | iters = %-4d | max.iters = %d | %s | rate = %.3e | f(xk) = %.3e | %.3f s\n", ...
        n, h_grad_ag(i), h_hess_ag(i), gradfk_norm, k, kmax, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
        last_grad_ratio(gradfseq), fk, tempo);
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
