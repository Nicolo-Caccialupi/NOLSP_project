%% NEWTON MODIFICATO, DIFFERENZE FINITE (1.2, punto 4)
% Stessi parametri di es1_2.m, sulla funzione a Hessiana non diagonale.
% Due casi: gradiente esatto e Hessiana approssimata; gradiente e Hessiana
% entrambi approssimati. h_grad e h_Hess scorrono su 1e-12, 1e-8, 1e-4.
clear;
%clc;
fprintf("Modified Newton, finite differences (non-diag. Hessian)\n");

ns = [2, 1e3, 1e5];
hs = [1e-12, 1e-8, 1e-4];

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

    for t = 1:length(hs)
        h_hess = hs(t);
        tic;
        [~, fk, gradfk_norm, k, ~, btseq, ~, gradfseq] = ...
            modified_newton_backtrack_fd_eg_aH(x0, f, gradf, h_hess, alpha0, ...
            kmax, tolgrad, c1, rho, btmax, beta, cholmax);
        tempo = toc;
        fprintf("eg_aH | h_Hess = %.0e | n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | bt_tot = %-4d | %s | rate = %.3e | %.3f s\n", ...
            h_hess, n, k, fk, gradfk_norm, sum(btseq), ...
            stop_reason(gradfk_norm, k, kmax, tolgrad), last_grad_ratio(gradfseq), tempo);
    end

    for tg = 1:length(hs)
        h_grad = hs(tg);
        for th = 1:length(hs)
            h_hess = hs(th);
            tic;
            [~, fk, gradfk_norm, k, ~, btseq, ~, gradfseq] = ...
                modified_newton_backtrack_fd_ag_aH(x0, f, h_grad, h_hess, alpha0, ...
                kmax, tolgrad, c1, rho, btmax, beta, cholmax);
            tempo = toc;
            fprintf("ag_aH | h_grad = %.0e | h_Hess = %.0e | n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | bt_tot = %-4d | %s | rate = %.3e | %.3f s\n", ...
                h_grad, h_hess, n, k, fk, gradfk_norm, sum(btseq), ...
                stop_reason(gradfk_norm, k, kmax, tolgrad), last_grad_ratio(gradfseq), tempo);
        end
    end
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
