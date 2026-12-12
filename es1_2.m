%% NEWTON MODIFICATO CON BACKTRACKING (1.2)
%for reference to the implementation see Chapter 3, slides 9 to 15

clear;
%clc;
fprintf("Modified Newton with backtracking: non-diag. Hessian\n")
da_plot = true; %set to false if you do not want to see the graph every time you launch the code
ns = [2, 1e3, 1e5];

alpha0 = 1;
kmax = 1000;
tolgrad = 1e-8;
c1 = 1e-4;
rho = 0.5;
btmax = 50;
beta = 1e-3; %suggested beta (see slide 15, chapter 3)
cholmax = 50; %maximum number of tentative choleski decompositions (would you define it otherwise?)

for i = 1:length(ns)
    n = ns(i);
    x0 = 2*ones(n, 1);

    %obj function, gradient, hessian
    f = @(x) 0.5 * sum( (x - 0.1 * ([x(2:end); x(1)].^2)).^2 );
    
    %gradf = @(x) x - ([x(2:end); x(1)].^2)/10 - [x(end); x(1:end-1)]/5 .* x + (x.^3)/50;
    gradf = @(x) (x(:) - ([x(2:end); x(1)].^2)/10) - (x(:)/5).*([x(end); x(1:end-1)]-(x.^2)/10);
    
    Hessf = @(x) spdiags([ ...
        -0.2 * x(1) * ones(n, 1), ...%sottodiag -(n-1): d(x_n, x_1) = -x_1 / 5
        -0.2 * [x(2:end); x(1)], ... %sottodiagonale -1
        1 - 0.2 * [x(end); x(1:end-1)] + 0.06 * (x.^2), ... %diagonale 0
        -0.2 * x, ...%sovradiagonale 1
        -0.2 * x(1) * ones(n, 1) ...%sovradiag (n-1): d(x_1, x_n) = -x_1 / 5
        ], [-(n-1), -1, 0, 1, (n-1)], n, n);  %spdiasg(diagonals with non-null elements, dimensions)
    
    tic;
    [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
        modified_newton_backtrack(x0, f, gradf, Hessf, alpha0,...
        kmax, tolgrad, c1, rho, btmax, beta, cholmax);
    tempo = toc;

    fprintf('n = %-6d | k = %-4d | f(xk) = %.3e | grad.norm = %.3e | bt_tot = %-4d | tempo = %.3f s\n', ...
        n, k, fk, gradfk_norm, sum(btseq), tempo);
    if da_plot
        % Grafico di convergenza (semilogy)
        figure;
        semilogy(0:k, fkseq, '-o', 'LineWidth', 1.3, 'MarkerSize', 5, 'DisplayName', 'f(x_k)');
        hold on;
        semilogy(0:k, gradfseq, '-s', 'LineWidth', 1.3, 'MarkerSize', 5, 'DisplayName', '||\nabla f(x_k)||');
        yline(tolgrad, '--r', 'LineWidth', 1.1, 'DisplayName', 'tol_{grad}');
        grid on;
        xlabel('Iterazione k');
        ylabel('Valore (scala log)');
        legend('Location', 'best');
        title(sprintf('Modified Newton + Backtracking - Problem 76 (n = %d)', n));
    end
end
