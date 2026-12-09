%% nonlinear conjugated gradient with fletcher-reeves (for non-diag. Hessian)
clear
%clc
ns = [2, 1e3, 1e5]; %dimensions of the problem

alpha0 = 1;  %alpha=1 seems to be optimal, after a few tests
kmax = 1000; %not really relevant, as long as there is convergence
tolgrad = 1e-8; %the higher is tolgrad, the higher is the number of steps needed for convergence
c1 = 1e-4; %already fixed during lectures
rho = 0.5; %a bigger rho causes armijo to be not satisfied, a smaller rho delays convergence
btmax = 50; %unnecessary if armijo is always satisfied, otherwise take it bigger (e.g. =100)

for i = 1:length(ns)
    n = ns(i);
    %objective function, f
    f = @(x) 0.5*(sum((x(1:end-1) - (x(2:end).^2)/10).^2) + (x(end) - (x(1)^2)/10)^2);
    x0 = 2 * ones(n, 1); %starting guess
    %gradient of f
    gradf = @(x) (x(:) - ([x(2:end); x(1)].^2)/10) - (x(:)/5).*([x(end); x(1:end-1)]-(x.^2)/10);
    
    tic;
    [xk, fk, gradfk_norm, k, ~, ~, fkseq, gradfseq] = cg_fletcher_reeves( ...
        x0, f, gradf, alpha0, kmax, tolgrad, c1, rho, btmax);
    tempo = toc;

    fprintf('n = %-6d | k = %-2d || f(xk) = %.3e | grad.norm = %.3e | tempo = %.3f s\n', ...
        n, k, fk, gradfk_norm, tempo);
end

%% plot (of all gradfk and all fk)   ---   OPTIONAL/JUST A CHECK
%the following is just a check to see whether the method converges. 
%This is not to be included in the report
%you can see that the norm of gradf is approx 1e-9 (< tol_grad = 1e-8) and
%thus we can suppose to have found a minimum. The low number of iterates
%needed (<20 even for n=1e5) and the fact that f(xk) seems to be converging
% to 0 confirm this assumption. 
%Indeed the minimum should be x* = zeros(n,1), as the function is a sum of squares 
%and is non-positive iff x = zeros(n,1).

%NOTE: I added fkseq and gradfseq in the output of cg_fletcher_reeves
%precisely to use them here; they were not considered by the professor

figure;
semilogy(0:k, fkseq, '-o', 'DisplayName', 'f(x_k)');
hold on;
semilogy(0:k, gradfseq, '-s', 'DisplayName', '||\nabla f(x_k)||');
grid on;
xlabel('Iterazione k');
ylabel('Valore (scala log)');
legend;
title(sprintf('Convergenza Fletcher-Reeves (n = %d)', n));
