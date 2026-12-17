%% FLETCHER-REEVES, GRADIENTE APPROSSIMATO (1.1, punto 4)
% Stessi parametri di es1_1.m. Fletcher-Reeves non usa l'Hessiana, quindi
% l'unico caso con differenze finite è il gradiente approssimato.
% Il caso a gradiente esatto resta es1_1.m.
clear;
%clc;
fprintf("Fletcher-Reeves, approximated gradient (non-diag. Hessian)\n");

ns = [2, 1e3, 1e5];
hs = [1e-12, 1e-8, 1e-4];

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

    for t = 1:length(hs)
        h_grad = hs(t);
        tic;
        [~, fk, gradfk_norm, k, ~, ~, ~, gradfseq] = cg_fletcher_reeves_fd_ag( ...
            x0, f, h_grad, alpha0, kmax, tolgrad, c1, rho, btmax);
        tempo = toc;

        fprintf("h_grad = %.0e | n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | %s | rate = %.3e | %.3f s\n", ...
            h_grad, n, k, fk, gradfk_norm, stop_reason(gradfk_norm, k, kmax, tolgrad), ...
            last_grad_ratio(gradfseq), tempo);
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
