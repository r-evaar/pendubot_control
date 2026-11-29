$$
\begin{aligned}
P_{x1} &= r_1\sin(q_1) \\
P_{y1} &= -r_1\cos(q_1) \\
\\
P_{x2} &= l_1\sin(q_1)+r_2\sin(q_1+q_2) \\
P_{y2} &= -l_1\cos(q_1)-r_2\cos(q_1+q_2) \\
\\
v_{1x} &= \dot{P}_{x1}=r_1\cos(q_1)\dot{q}_1 \\
v_{1y} &= \dot{P}_{y1}=r_1\sin(q_1)\dot{q}_1 \\
v_1^2 &= v_{1x}^2+v_{1y}^2 \\
&= r_1^2\dot{q}_1^2\big[\cos^2(q_1)+\sin^2(q_1)\big] \\
&= r_1^2\dot{q}_1^2 \\
\\
v_{2x} &= \dot{P}_{x2}
= l_1\cos(q_1)\dot{q}_1+r_2\cos(q_1+q_2)(\dot{q}_1+\dot{q}_2) \\
v_{2y} &= \dot{P}_{y2}
= l_1\sin(q_1)\dot{q}_1+r_2\sin(q_1+q_2)(\dot{q}_1+\dot{q}_2) \\
v_2^2 &= v_{2x}^2+v_{2y}^2 \\
&= l_1^2\dot{q}_1^2\big[\cos^2(q_1)+\sin^2(q_1)\big] \\
&\quad +r_2^2(\dot{q}_1+\dot{q}_2)^2
\big[\cos^2(q_1+q_2)+\sin^2(q_1+q_2)\big] \\
&\quad +2l_1r_2\dot{q}_1(\dot{q}_1+\dot{q}_2)
\big[\cos(q_1)\cos(q_1+q_2)+\sin(q_1)\sin(q_1+q_2)\big] \\
&= l_1^2\dot{q}_1^2+r_2^2(\dot{q}_1+\dot{q}_2)^2
+2l_1r_2\dot{q}_1(\dot{q}_1+\dot{q}_2)\cos(q_2) \\
\\
\omega_1 &= \frac{d}{dt}(q_1)=\dot{q}_1 \\
\omega_2 &= \frac{d}{dt}(q_1+q_2)=\dot{q}_1+\dot{q}_2 \\
\\
T_1 &= \frac{1}{2}m_1v_1^2+\frac{1}{2}I_1\omega_1^2 \\
&= \frac{1}{2}\big[m_1r_1^2+I_1\big]\dot{q}_1^2 \\
\\
T_2 &= \frac{1}{2}m_2v_2^2+\frac{1}{2}I_2\omega_2^2 \\
&= \frac{1}{2}m_2l_1^2\dot{q}_1^2
+\frac{1}{2}\big[m_2r_2^2+I_2\big](\dot{q}_1+\dot{q}_2)^2 \\
&\quad +m_2l_1r_2\cos(q_2)\dot{q}_1(\dot{q}_1+\dot{q}_2) \\
\\
T &= T_1+T_2 \\
&= \frac{1}{2}\big[I_1+m_1r_1^2+m_2l_1^2\big]\dot{q}_1^2
+\frac{1}{2}\big[I_2+m_2r_2^2\big](\dot{q}_1+\dot{q}_2)^2 \\
&\quad +m_2l_1r_2\cos(q_2)\dot{q}_1(\dot{q}_1+\dot{q}_2) \\
\\
a &= I_1+m_1r_1^2+m_2l_1^2 \\
b &= m_2l_1r_2 \\
d &= I_2+m_2r_2^2 \\
\\
T &= \frac{1}{2}a\dot{q}_1^2
+\frac{1}{2}d\big[\dot{q}_1^2+2\dot{q}_1\dot{q}_2+\dot{q}_2^2\big]
+b\cos(q_2)\big[\dot{q}_1^2+\dot{q}_1\dot{q}_2\big] \\
&= \frac{1}{2}\big[a+d+2b\cos(q_2)\big]\dot{q}_1^2
+\big[d+b\cos(q_2)\big]\dot{q}_1\dot{q}_2
+\frac{1}{2}d\dot{q}_2^2 \\
\\
U_1 &= m_1gP_{y1}=-m_1gr_1\cos(q_1) \\
U_2 &= m_2gP_{y2}=-m_2gl_1\cos(q_1)-m_2gr_2\cos(q_1+q_2) \\
U &= U_1+U_2 \\
&= -\big[m_1r_1+m_2l_1\big]g\cos(q_1)-m_2gr_2\cos(q_1+q_2) \\
\\
E &= T+U \\
L &= T-U \\
&= \frac{1}{2}\big[a+d+2b\cos(q_2)\big]\dot{q}_1^2
+\big[d+b\cos(q_2)\big]\dot{q}_1\dot{q}_2
+\frac{1}{2}d\dot{q}_2^2 \\
&\quad +\big[m_1r_1+m_2l_1\big]g\cos(q_1)+m_2gr_2\cos(q_1+q_2) \\
\\
\frac{d}{dt}\bigg[\frac{\partial L}{\partial\dot{q}_i}\bigg]
-\frac{\partial L}{\partial q_i}
&= \tau_i,\qquad (\tau_1,\tau_2)=(u,0) \\
\\
\frac{\partial L}{\partial\dot{q}_1}
&= \big[a+d+2b\cos(q_2)\big]\dot{q}_1
+\big[d+b\cos(q_2)\big]\dot{q}_2 \\
\frac{d}{dt}\bigg[\frac{\partial L}{\partial\dot{q}_1}\bigg]
&= \big[a+d+2b\cos(q_2)\big]\ddot{q}_1
-2b\sin(q_2)\dot{q}_1\dot{q}_2 \\
&\quad +\big[d+b\cos(q_2)\big]\ddot{q}_2
-b\sin(q_2)\dot{q}_2^2 \\
\frac{\partial L}{\partial q_1}
&= -\big[m_1r_1+m_2l_1\big]g\sin(q_1)-m_2gr_2\sin(q_1+q_2) \\
\\
u &= \frac{d}{dt}\bigg[\frac{\partial L}{\partial\dot{q}_1}\bigg]
-\frac{\partial L}{\partial q_1} \\
&= \big[a+d+2b\cos(q_2)\big]\ddot{q}_1
+\big[d+b\cos(q_2)\big]\ddot{q}_2 \\
&\quad -b\sin(q_2)\big[2\dot{q}_1\dot{q}_2+\dot{q}_2^2\big]
+\big[m_1r_1+m_2l_1\big]g\sin(q_1)+m_2gr_2\sin(q_1+q_2) \\
\\
\frac{\partial L}{\partial\dot{q}_2}
&= \big[d+b\cos(q_2)\big]\dot{q}_1+d\dot{q}_2 \\
\frac{d}{dt}\bigg[\frac{\partial L}{\partial\dot{q}_2}\bigg]
&= \big[d+b\cos(q_2)\big]\ddot{q}_1
-b\sin(q_2)\dot{q}_1\dot{q}_2+d\ddot{q}_2 \\
\frac{\partial L}{\partial q_2}
&= -b\sin(q_2)\dot{q}_1^2-b\sin(q_2)\dot{q}_1\dot{q}_2
-m_2gr_2\sin(q_1+q_2) \\
\\
0 &= \frac{d}{dt}\bigg[\frac{\partial L}{\partial\dot{q}_2}\bigg]
-\frac{\partial L}{\partial q_2} \\
&= \big[d+b\cos(q_2)\big]\ddot{q}_1+d\ddot{q}_2
-b\sin(q_2)\dot{q}_1\dot{q}_2 \\
&\quad +b\sin(q_2)\dot{q}_1^2+b\sin(q_2)\dot{q}_1\dot{q}_2
+m_2gr_2\sin(q_1+q_2) \\
&= \big[d+b\cos(q_2)\big]\ddot{q}_1+d\ddot{q}_2
+b\sin(q_2)\dot{q}_1^2+m_2gr_2\sin(q_1+q_2) \\
\\
M(q) &=
\begin{bmatrix}
a+d+2b\cos(q_2) & d+b\cos(q_2) \\
d+b\cos(q_2) & d
\end{bmatrix} \\
c(q,\dot{q}) &=
\begin{bmatrix}
-b\sin(q_2)\big[2\dot{q}_1\dot{q}_2+\dot{q}_2^2\big] \\
b\sin(q_2)\dot{q}_1^2
\end{bmatrix} \\
G(q) &=
\begin{bmatrix}
\big[m_1r_1+m_2l_1\big]g\sin(q_1)+m_2gr_2\sin(q_1+q_2) \\
m_2gr_2\sin(q_1+q_2)
\end{bmatrix} \\
\\
M(q)\ddot{q}+c(q,\dot{q})+G(q)
&= \begin{bmatrix}u\\0\end{bmatrix} \\
M(q)\ddot{q}
&= \begin{bmatrix}u\\0\end{bmatrix}-c(q,\dot{q})-G(q) \\
\\
\rho_1 &= u-c_1-G_1 \\
\rho_2 &= -c_2-G_2 \\
\Delta &= M_{11}M_{22}-M_{12}^2 \\
&= \big[a+d+2b\cos(q_2)\big]d-\big[d+b\cos(q_2)\big]^2 \\
&= ad-b^2\cos^2(q_2) \\
\\
\begin{bmatrix}\ddot{q}_1\\\ddot{q}_2\end{bmatrix}
&= \frac{1}{\Delta}
\begin{bmatrix}M_{22}&-M_{12}\\-M_{12}&M_{11}\end{bmatrix}
\begin{bmatrix}\rho_1\\\rho_2\end{bmatrix} \\
\ddot{q}_1 &= \frac{M_{22}\rho_1-M_{12}\rho_2}{\Delta} \\
\ddot{q}_2 &= \frac{M_{11}\rho_2-M_{12}\rho_1}{\Delta} \\
\\
x &= \begin{bmatrix}q_1\\q_2\\\dot{q}_1\\\dot{q}_2\end{bmatrix} \\
\dot{x} &= f(x,u)
= \begin{bmatrix}
\dot{q}_1 \\
\dot{q}_2 \\
(M_{22}\rho_1-M_{12}\rho_2)/\Delta \\
(M_{11}\rho_2-M_{12}\rho_1)/\Delta
\end{bmatrix}
\end{aligned}
$$
