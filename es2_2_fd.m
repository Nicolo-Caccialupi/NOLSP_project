%% NEWTON MODIFICATO DIAGONALE, DIFFERENZE FINITE (2.2, punto 4)
% Due casi: gradiente esatto e Hessiana approssimata; gradiente e Hessiana
% entrambi approssimati. Il gradiente approssimato è una differenza centrata di f.
% Hessiana dal gradiente esatto con differenza in avanti.
% Passi scelti tra quelli del PDF. Parametri uguali a es2_2.m.
clear;
%clc;
fprintf("Diagonal modified Newton, finite differences\n");

ns = [2, 1e3, 1e5];
h_hess_eg = [1e-4, 1e-4, 1e-4];
h_grad_ag = [1e-12, 1e-4, 1e-4];
h_hess_ag = [1e-4, 1e-4, 1e-4];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.5;
btmax = 50;
beta = 1e-3;
cholmax = 50;

for j = 1:length(ns)
    n = ns(j);
    x0 = ones(n, 1);
    i = (1:n)';
    gamma = 1;
    f = @(x) sum(i .* (1 - cos(x) + gamma * sin([0; x(1:end-1)]) - gamma * sin([x(2:end); 0])));
    gradf = @(x) [ i(1:end-1) .* sin(x(1:end-1)) + 2 * cos(x(1:end-1)); ...
                   i(end)     .* sin(x(end))     - (i(end) - 1) * cos(x(end)) ];

    tic;
    [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = ...
        diagonal_modified_newton_fd_eg_aH(x0, f, gradf, h_hess_eg(j), alpha0, ...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;
    fprintf("n = %-6d | grad = true | h_grad = - | Hess = FD | h_Hess = %.0e | grad.norm = %.3e | iters = %-4d | max.iters = %d | %s | rate = %.3e | f(xk) = %.3e | %.3f s\n", ...
        n, h_hess_eg(j), gradfk_norm, k, kmax, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
        last_grad_ratio(gradfseq), fk, tempo);

    tic;
    [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = ...
        diagonal_modified_newton_fd_ag_aH(x0, f, h_grad_ag(j), h_hess_ag(j), alpha0, ...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;
    fprintf("n = %-6d | grad = FD | h_grad = %.0e | Hess = FD | h_Hess = %.0e | grad.norm = %.3e | iters = %-4d | max.iters = %d | %s | rate = %.3e | f(xk) = %.3e | %.3f s\n", ...
        n, h_grad_ag(j), h_hess_ag(j), gradfk_norm, k, kmax, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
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
if isfinite(gradfk_norm) && gradfk_norm < tolgrad
    result = "minimum";
elseif k >= kmax
    result = "max iters";
else
    result = "stopped early";
end
end
