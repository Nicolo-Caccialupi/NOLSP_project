%% FLETCHER-REEVES, GRADIENTE APPROSSIMATO (1.1, punto 4)
% Fletcher-Reeves non usa l'Hessiana, quindi l'unico caso con differenze
% finite è il gradiente approssimato, con differenza centrata di f.
% Passi scelti tra quelli del PDF. Parametri uguali a es1_1.m.
clear;
%clc;
fprintf("Fletcher-Reeves, approximated gradient (non-diag. Hessian)\n");

ns = [2, 1e3, 1e5];
h_grad = [1e-8, 1e-8, 1e-8];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.5;
btmax = 50;

for i = 1:length(ns)
    n = ns(i);
    x0 = 2 * ones(n, 1);
    f = @(x) 0.5 * (sum((x(1:end-1) - (x(2:end).^2) / 10).^2) + (x(end) - (x(1)^2) / 10)^2);

    tic;
    [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = cg_fletcher_reeves_fd_ag( ...
        x0, f, h_grad(i), alpha0, kmax, tolgrad, c1, rho, btmax);
    tempo = toc;

    fprintf("n = %-6d | grad = FD | h_grad = %.0e | Hess = - | h_Hess = - | grad.norm = %.3e | iters = %-4d | max.iters = %d | %s | rate = %.3e | f(xk) = %.3e | %.3f s\n", ...
        n, h_grad(i), gradfk_norm, k, kmax, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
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
