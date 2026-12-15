function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    diagonal_modified_newton(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
%Newton method modified with backtracking (for diagonal hessian)

% Function handle for the Armijo condition
farmijo = @(fk, alpha, c1_gradfk_pk) fk + alpha * c1_gradfk_pk;

n = length(x0);
%here In is simply  ones(n,1), so it's not needed to define Bk;

xseq = zeros(n, kmax); % n-by-k matrix where columns are the iterates xk
fkseq = zeros(1, kmax); % sequence of f(x)
gradfseq = zeros(1, kmax); % sequence of norms of the gradient
btseq = zeros(1, kmax); % 1-by-k vector of backtracking counts

% Initialisations
k = 0;
xk = x0;
fk = f(xk);
f0 = fk;
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
grad0 = gradfk_norm;

while k < kmax && gradfk_norm >= tolgrad
    Hk = Hessf(xk); %hessian of f, evaluated in xk (it's a n*1 vector)
    
    min_diag = min(Hk);  %minimum value of the elements of Hk
    if min_diag > 0 %if all diagonal elements of the hessiam are >0, set tau=0
        tau = 0;
    else %else set tau:= beta - min_diag (min of diag elements of the hessian)
        tau = beta - min_diag;  %(beta is given)
    end

    %build Bk = Hk + Ek; where Ek := tau_k * I, so that it's pos.def. Here
    %I is actually just a vector of ones, so it's omitted
    %as Bk is diagonal as well, I just check that all diagonal entries are >0 
    Bk_is_pos_def = false;
    for j = 0:cholmax  
        Bk = Hk + tau;   %check whether Hk+tau*I is positive definite 
        if all(Bk>0)
            Bk_is_pos_def = true;  %choleski works: we're done, Bk is valid
            break
        end
        tau = max(2*tau, beta); %Bk is not pos.def.: set tau_k differently
    end

    if Bk_is_pos_def == false %error: we couldn't find a pos. def. Bk
        warning(['ATTENTION: Cholesky decomposition failed after jmax steps (iteration ', ...
            num2str(k), ')!'])
        break
    end
    
    % Solve Bk * pk = -gradfk (with element by element division)
    pk = -gradfk ./ Bk;
    %pk = Bk \ (-gradfk); here doesn't work, as pk would become 1*1, i.e. a scalar
    % however, I could use pk = spdiags(Bk, 0, n, n) \ (-gradfk);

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
        warning(['ATTENTION: Armijo NOT satisfied after all BT steps (iteration ', ...
            num2str(k), ')!'])
        break
    end

    % Update values for next iterate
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

% Trim sequences to actual number of iterations k and prepend initial values
xseq = [x0, xseq(:, 1:k)];
btseq = btseq(1:k);
fkseq = [f0, fkseq(1:k)];
gradfseq = [grad0, gradfseq(1:k)];
end