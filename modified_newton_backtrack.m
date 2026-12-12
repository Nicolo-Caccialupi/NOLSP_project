function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    modified_newton_backtrack(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
% Function handle for the armijo condition
farmijo = @(fk, alpha, c1_gradfk_pk) fk + alpha * c1_gradfk_pk;

n = length(x0);
In = speye(n); %equivalent to sparse(eye(n)), but less heavy to store

xseq = zeros(length(x0), kmax); %n-by-k matrix where the columns are the elements xk
fkseq = zeros(1, kmax); %sequence of f(x)
gradfseq = zeros(1, kmax); %sequence of norms of the gradient 
btseq = zeros(1, kmax); %1-by-k vector where the elements are the number of backtracking

%initialisations
k = 0;
xk = x0;
fk = f(xk);
f0 = fk;
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
grad0 = gradfk_norm;

while k < kmax && gradfk_norm >= tolgrad
    Hk = Hessf(xk); %hessian of f, valued in xk
    
    min_diag = min(diag(Hk));  %minimum value of the diagonal elements of Hk
    if min_diag > 0 %if all diagonal elements of the hessiam are >0, set tau=0
        tau = 0;
    else %else set tau:= beta - min_diag (min of diag elements of the hessian)
        tau = beta - min_diag;  %(beta is given)
    end

    %build Bk = Hk + Ek; where Ek := tau_k * I, so that it's pos.def.
    Bk_is_pos_def = false;
    for j = 0:cholmax  
        Bk = Hk + tau * In;   %check whether Hk+tau*I is positive definite 
        [R, flag, p] = chol(Bk, "vector"); %R is the choleski factor; flag is 0 iff the 
        % choleski decomp. works; p is the permutation matrix (valid only for sparse matrices)
        if flag == 0
            Bk_is_pos_def = true;  %choleski works: we're done, Bk is valid
            break
        end
        tau = max(2*tau, beta); %Bk is not pos.def.: set tau_k differently
    end

    if Bk_is_pos_def == false %error: we couldn't find a pos. def. Bk
        warning(['ATTENTION: Cholesky modification failed after jmax steps (iteration ', ...
            num2str(k), ')!'])
        break
    end
   
    % 3. Risoluzione del sistema Bk * pk = -gradfk sfruttando R e permutazione p
    %pk = zeros(n, 1);
    %pk(p) = R \ (R' \ (-gradfk(p)));
    %now find pk s.t. Bk*p = -gradfk, then use pk to update xk
    pk = Bk \ (-gradfk);

    if pk' * gradfk >= 0  %we may have found a pk which is not a descent direction
        warning(['ATTENTION: pk IS NOT A DESCENT DIRECTION (iteration ', ...
            num2str(k), ')!'])
        break
    end

    %backtracking linesearch (armijo): reset the value of alpha
    alpha = alpha0; 
    % Compute the candidate new xk
    xnew = xk + alpha * pk;
    % Compute the value of f in the candidate new xk
    fnew = f(xnew);
    c1_gradfk_pk = c1 * gradfk' * pk;
    bt = 0;
    % Backtracking strategy: 2nd condition is the Armijo condition not satisfied
    while bt < btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        alpha = rho * alpha; % Reduce the value of alpha
        % Update xnew and fnew w.r.t. the reduced alpha
        xnew = xk + alpha * pk;
        fnew = f(xnew);
        bt = bt + 1; %increase the counter of backtracking
    end

    if bt == btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        warning(['ATTENTION: armijo NOT satisfied after all BT steps (iteration ', ...
            num2str(k), ')!'])
        break
    end

    %update values for the next iterate
    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);

    k = k + 1;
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
% Add x0 at the beginning of xseq (otherwise the first el. is x1)
xseq = [x0, xseq];
fkseq = [f0, fkseq]; %and do the same to the rest
gradfseq = [grad0, gradfseq];
end