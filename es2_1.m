%conj grad nonlineare con polak ribiere e precondizionamento
clear
%clc
ns = [2, 1e3, 1e5];
fprintf("Conj. gradient method with Polak-Ribière (diag. hessian)\n")

alpha0 = 1; 
kmax = 1000; 
tolgrad = 1e-8; 
c1 = 1e-4;  %already fixed in laboratories
rho = 0.7;  % !!!here I changed rho to 0.7, from 0.5 !!! 
btmax = 50;

for n = ns
    x0 = ones(n, 1);
    i = (1:n)'; %needed to compute the gradient and the hessian
   
    gamma = 1; %as p=0, gamma == 1 for all i
    f = @(x) sum(i .* (1 - cos(x) + gamma * sin([0; x(1:end-1)]) - gamma * sin([x(2:end); 0])));
    %where x0 = x_n+1 = 0

    gradf = @(x) [ i(1:end-1) .* sin(x(1:end-1)) + 2 * cos(x(1:end-1)); ...
                   i(end)     .* sin(x(end))     - (i(end) - 1) * cos(x(end)) ];
    %written as a vector only containing its diagonal elements
    Hessf = @(x) [ i(1:end-1) .* cos(x(1:end-1)) - 2 * sin(x(1:end-1)); ...
                       i(end)     .* cos(x(end))     + (i(end) - 1) * sin(x(end)) ];

    tic;
    [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = cg_polak_ribiere( ...
        x0, f, gradf, Hessf, alpha0, kmax, tolgrad, c1, rho, btmax);
    time = toc;

    fprintf('n = %-6d | k = %-4d |  | f(xk) = %.3e | grad.norm = %.3e | tempo = %.3f s\n', ...
        n, k, fk, gradfk_norm, time);
    
end

%% grafico 1 
%this plot shows that gradfk is < tol_grad = 1e-8
%and that f(xk) reaches the solution f(x*)
figure;

subplot(2, 1, 1);
plot(0:k, fkseq(1,:), '-o', 'LineWidth', 1.3, 'MarkerSize', 5);
grid on;
xlabel('Iterazione k');
ylabel('f(x_k)');
title(sprintf('Convergenza Polak-Ribière (diag. Hess.) (n = %d)', n));

subplot(2, 1, 2);
semilogy(0:k, gradfseq, '-s', 'LineWidth', 1.3, 'MarkerSize', 5);
hold on;
yline(tolgrad, '--r', 'LineWidth', 1.2, 'DisplayName', 'tol_{grad}');
grid on;
xlabel('Iterazione k');
ylabel('||\nabla f(x_k)|| (scala log)');
legend('||\nabla f(x_k)||', 'tol_{grad}', 'Location', 'best');


%% diagnostica sul backtracking 
%mi serviva per capire perché il codice non funzionava, non serve veramente
figure('Name', sprintf('Diagnostica stallo n = %d', n));
bar(1:k, btseq);
grid on;
xlabel('Iterazione k');
ylabel('Numero di backtracking (bt)');
title(sprintf('Passi di backtracking per iterazione (n = %d)', n));