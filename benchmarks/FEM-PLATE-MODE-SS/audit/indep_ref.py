import math
from decimal import Decimal, getcontext
getcontext().prec = 50

# Parameters (from case.json)
NU = Decimal("0.3")
A = Decimal("1.0")
B = Decimal("1.0")
H = Decimal("0.01")
E = Decimal("210000000000")
RHO = Decimal("7800")

# D = E h^3 / (12 (1 - nu^2))
D = E * H**3 / (Decimal(12) * (Decimal(1) - NU**2))
print("D =", D)

# Navier: omega_mn = pi^2 * sqrt(D/(rho h)) * ((m/a)^2 + (n/b)^2), m=n=1
# Use high-precision pi
pi = Decimal(3.14159265358979323846264338327950288419716939937510)
pi2 = pi**2
rho_h = RHO * H
D_over_rh = D / rho_h
sqrt_D_over_rh = D_over_rh.sqrt()
wave = (Decimal(1)/A)**2 + (Decimal(1)/B)**2   # (m/a)^2+(n/b)^2 = 2
omega = pi2 * sqrt_D_over_rh * wave
f = omega / (Decimal(2)*pi)
print("sqrt(D/rho h) =", sqrt_D_over_rh)
print("omega_11 (independent, high-prec) =", omega)
print("f_11   (independent, high-prec)   =", f)

# Cross-check via frequency parameter: omega a^2 sqrt(rho h / D) = pi^2 (m^2+n^2) = 2 pi^2
param = omega * A**2 * (rho_h / D).sqrt()
print("freq param omega*a^2*sqrt(rho h/D) =", param, " (expect 2*pi^2 =", 2*pi2, ")")

# Compare to reported ref
rep_omega = Decimal("309.94224")
rep_f = Decimal("49.32884")
print()
print("reported ref omega_11 =", rep_omega, " rel diff vs independent =", abs(omega-rep_omega)/rep_omega)
print("reported ref f_11     =", rep_f, " rel diff vs independent =", abs(f-rep_f)/rep_f)

# Also compute the task-spec formula: omega_11 = 2 pi^2 sqrt(D/rho h)/a^2
omega_spec = Decimal(2)*pi2*sqrt_D_over_rh/A**2
print()
print("task-spec formula omega_11 =", omega_spec)
