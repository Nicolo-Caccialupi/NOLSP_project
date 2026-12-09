function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_fletcher_reeves(x0, f, gradf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax)

% Function handle for the armijo condition
farmijo = @(fk, alpha, c1_gradfk_pk) fk + alpha * c1_gradfk_pk;

% Initializations
xseq = zeros(length(x0), kmax); %n-by-k matrix where the columns are the elements xk
fkseq = zeros(1, kmax); %sequence of f(x)
gradfseq = zeros(1, kmax); %sequence of norms of the gradient 
btseq = zeros(1, kmax); %1-by-k vector where the elements are the number of backtracking

%initialisation
k = 0;
xk = x0;
fk = f(xk);
f0 = fk;

gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
grad0 = gradfk_norm;

% Compute the descent direction
pk = -gradfk; %first s.d.; then it's updated

while k < kmax && gradfk_norm >= tolgrad
    
    % Reset the value of alpha
    alpha = alpha0; 
    % Compute the candidate new xk
    xnew = xk + alpha * pk;
    % Compute the value of f in the candidate new xk
    fnew = f(xnew);
    c1_gradfk_pk = c1 * gradfk' * pk;
    bt = 0;
    % Backtracking strategy: 
    % 2nd condition is the Armijo condition not satisfied
    while bt < btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        % Reduce the value of alpha
        alpha = rho * alpha;
        % Update xnew and fnew w.r.t. the reduced alpha
        xnew = xk + alpha * pk;
        fnew = f(xnew);
        % Increase the counter by one
        bt = bt + 1; %number of backtracking
    end
    if bt == btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        warning(['ATTENTION: armijo NOT satisfied after all BT steps (iteration ', ...
            num2str(k), ')!'])
        break
    end

    old_gradfk = gradfk; %needed for the denominator of fletcher-reeves
    % Update xk, fk, gradfk_norm
    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);
    %update the descent direction with beta
    betak = (gradfk' * gradfk)/(old_gradfk' * old_gradfk);
    pk = -gradfk + betak * pk;
    % Increase the step by one
    k = k + 1;
    % Store current xk in xseq as well as bt iterations in btseq, and everything else
    xseq(:, k) = xk;
    btseq(k) = bt;
    fkseq(k) = fk;
    gradfseq(k) = gradfk_norm;
end
% "Cut" sequences to their correct size
xseq = xseq(:, 1:k);
btseq = btseq(1:k);
fkseq = fkseq(1:k);
gradfseq = gradfseq(1:k);
% "Add" x0 at the beginning of xseq (otherwise the first el. is x1)
xseq = [x0, xseq];
fkseq = [f0, fkseq]; %and do the same to the rest
gradfseq = [grad0, gradfseq];
end