%% NEWTON MODIFICATO CON BACKTRACKING PER HESSIANA DIAGONALE (2.2)
%for reference to the implementation see Chapter 3, slides 9 to 15

clear;
%clc;
fprintf("Modified Newton with backtracking: diagonal Hessian\n")
show_plot = true; %set to false if you do not want to see the graph every time you launch the code
ns = [2, 1e3, 1e5];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.5;
btmax = 50;
beta = 1e-3; %suggested beta (see slide 15, chapter 3)
cholmax = 50; %maximum number of tentative choleski decompositions (would you define it otherwise?)

for j = 1:length(ns)
    n = ns(j);

    %obj function, gradient, hessian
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
    [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
        diagonal_modified_newton(x0, f, gradf, Hessf, alpha0,...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;

    fprintf('n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | bt_tot = %-4d | tempo = %.3f s\n', ...
        n, k, fk, gradfk_norm, sum(btseq), tempo);
    if show_plot
        figure('Name', sprintf('Problem 76 - n = %d', n));

        % Subplot 1: Valore della funzione obiettivo (scala lineare per supportare valori negativi)
        subplot(2, 1, 1);
        plot(0:k, fkseq, '-o', 'LineWidth', 1.3, 'MarkerSize', 5);
        grid on;
        xlabel('Iterazione k');
        ylabel('f(x_k)');
        title(sprintf('Funzione obiettivo - Diagonal Newton (n = %d)', n));

        % Subplot 2: Norma del gradiente (scala semilogaritmica)
        subplot(2, 1, 2);
        semilogy(0:k, max(gradfseq, realmin), '-s', 'LineWidth', 1.3, 'MarkerSize', 5, 'DisplayName', '||\nabla f(x_k)||');
        hold on;
        yline(tolgrad, '--r', 'LineWidth', 1.1, 'DisplayName', 'tol_{grad}');
        hold off;
        grid on;
        xlabel('Iterazione k');
        ylabel('||\nabla f(x_k)|| (scala log)');
        legend('Location', 'best');
        title(sprintf('Norma del gradiente - Diagonal Newton (n = %d)', n));
    end
end
