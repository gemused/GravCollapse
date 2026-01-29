import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import MultipleLocator
from scipy.signal import welch, find_peaks, detrend
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pathlib import Path
import PIL
from scipy.special import lambertw


plt.rcParams['axes.linewidth'] = 1.5
font = {'fontname':'Hiragino Maru Gothic Pro'}

# ============================================================
# Paths
# ============================================================

PATH_GravCollapse = Path.cwd().parent
PATH_plots = PATH_GravCollapse / "dist" / "plots"
PATH_frames = PATH_GravCollapse / "dist" / "frames"


# ============================================================
# Constants (SI units)
# ============================================================

G = 6.67430e-11  
DAY = 86400.0   
WEEK = 7 * DAY
YEAR = 365.25 * DAY   
MONTH = YEAR / 12

M_sun = 1.98847e30                        
M_earth = 5.97217e24     
M_jup = 1898.13e24

AU = 1.495978707e11   
kpc = 3.086e19


# ============================================================
# Core functions
# ============================================================

def compute_accelerations(positions, masses, softening):
    N = len(masses)
    a = np.zeros_like(positions)
    for i in range(N):
        r = positions - positions[i]
        dist2 = np.sum(r**2, axis=1) + softening**2 # r^2
        invr3 = np.where(dist2 > 0, dist2**(-1.5), 0.0) #r^-3
        a[i] = G * np.sum((r * invr3[:, None]) * masses[:, None], axis=0) #(G*m*r)*(r^-3)
    return a

def kinetic_energy(velocities, masses):
    return 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))

def potential_energy(positions, masses, softening):
    N = len(masses)
    U = 0.0
    for i in range(N):
        rij = positions[i] - positions[i + 1 :]
        dist = np.sqrt(np.sum(rij**2, axis=1) + softening**2)
        U -= np.sum(G * masses[i] * masses[i + 1 :] / dist)
    return U

def leapfrog(positions, velocities, masses, dt, steps, halo_params, softening, record_every=10):
    N = len(masses)
    rec_steps = steps//record_every+1
    trajectories = np.zeros((rec_steps, N, 3))
    speeds = np.zeros((rec_steps, N ,3))
    times = np.zeros(rec_steps)
    KE = np.zeros(rec_steps)
    PE = np.zeros(rec_steps)
    TE = np.zeros(rec_steps)

    a = compute_accelerations(positions, masses, softening) + nfw_accelerations(positions, halo_params)
    v_half = velocities + 0.5 * dt * a

    rec = 0
    trajectories[rec], speeds[rec], times[rec] = positions, v_half, 0.0
    KE[rec], PE[rec] = kinetic_energy(velocities, masses), potential_energy(positions, masses, softening)
    TE[rec] = KE[rec] + PE[rec]

    for step in range(1, steps + 1):
        positions += dt * v_half
        a_new = compute_accelerations(positions, masses, softening) + nfw_accelerations(positions, halo_params)
        # print(a_new)
        v_half += dt * a_new
        if step % record_every == 0:
            rec += 1
            trajectories[rec], speeds[rec], times[rec] = positions.copy(), v_half.copy(), step * dt
            KE[rec] = kinetic_energy(v_half - 0.5 * dt * a_new, masses)
            PE[rec] = potential_energy(positions, masses, softening)
            TE[rec] = KE[rec] + PE[rec]
            # if step % record_every*10 == 0:
                # print(f'Step: {step}')

    return {"trajectories": trajectories, "times": times, "KE": KE, "PE": PE, "TE": TE, "speeds": speeds}

def rotation_curve_from_particles(positions, velocities, masses, r_bins):
    x = positions[:, 0]; y = positions[:, 1]
    vx = velocities[:, 0]; vy = velocities[:, 1]
    r = np.sqrt(x * x + y * y)
    phi = np.arctan2(y, x)
    vt = -vx * np.sin(phi) + vy * np.cos(phi)

    # bin centres
    rb_centers = 0.5 * (r_bins[:-1] + r_bins[1:])

    # compute cumulative mass sorted by r (once)
    idx = np.argsort(r)
    r_sorted = r[idx]
    m_sorted = masses[idx]
    M_cumsum = np.cumsum(m_sorted)

    # for each bin center, find number of particles with r <= rb (searchsorted)
    M_enc_bins = np.empty_like(rb_centers)
    vt_mean = np.empty_like(rb_centers)
    for i, rb in enumerate(rb_centers):
        j = np.searchsorted(r_sorted, rb, side='right')  # count <= rb
        M_enc_bins[i] = M_cumsum[j - 1] if j > 0 else 0.0
        # vt mean in the annulus r_bins[i] < r <= r_bins[i+1]
        mask = (r > r_bins[i]) & (r <= r_bins[i + 1])
        vt_mean[i] = np.mean(vt[mask]) if np.any(mask) else np.nan

    v_circ_bins = np.sqrt(np.where(rb_centers > 0, G * M_enc_bins / rb_centers, 0.0))
    return rb_centers, vt_mean, M_enc_bins, v_circ_bins

def nfw_accelerations(positions, halo_params):
    accelerations = np.zeros_like(positions)
    r = np.linalg.norm(positions,axis=1)

    concentration, virial_mass, scale_radius = halo_params['concentration parameter'], halo_params['virial mass'], halo_params['scale radius']

    virial_radius = concentration * scale_radius
    f_c = np.log(1 + concentration) - concentration / (1 + concentration)
    virial_density = virial_mass / (4 * np.pi * scale_radius**3 * f_c)

    for i in range(len(positions)):
        x = r[i] / virial_radius
        M_enc = 4 * np.pi * virial_density * scale_radius**3 * (np.log(1 + x) - x / (1 + x))
        a = G * M_enc / r[i]**2
        accelerations[i] = -a*positions[i]/r[i]
    return accelerations

# ============================================================
# Initial conditions
# ============================================================

def setup_sun_earth_jupiter():
    masses = np.array([M_sun, M_earth, M_jup])

    pos_sun  = np.array([0.0, 0.0, 0.0])
    pos_earth = np.array([AU, 0.0, 0.0])
    pos_jup   = np.array([5.2044 * AU, 0.0, 0.0])
    positions = np.vstack([pos_sun, pos_earth, pos_jup])


    ve_mag = np.sqrt(G * M_sun / AU)
    v_earth = ve_mag * np.array([0.0, 1.0, 0.0])  

    r_j = 5.2044 * AU
    vj_mag = np.sqrt(G * M_sun / r_j)
    v_jup = vj_mag * np.array([0.0, 1.0, 0.0])

    v_sun = np.zeros(3)

    velocities = np.vstack([v_sun, v_earth, v_jup])

    Rcm = np.sum(positions * masses[:, None], axis=0) / masses.sum()
    positions -= Rcm 

    Vcm = np.sum(velocities * masses[:, None], axis=0) / masses.sum()
    velocities -= Vcm  

    halo_params = {'scale radius': 1000, 
                   'concentration parameter': 1000,
                   'virial mass': 0}

    return positions, velocities, masses, halo_params

def setup_galaxy(N, M_baryon, r_scale, z_scale, halo_scale_radius, halo_concentration, virial_mass):

    # sample radii
    u = np.random.rand(N)
    R = -r_scale*np.log(1-u)
    #sample azimuths
    phi = np.random.rand(N)*2*np.pi
    #create positions
    x_pos = R*np.cos(phi)
    y_pos = R*np.sin(phi)
    z_pos = -z_scale*np.log(1-u)
    positions = np.vstack([x_pos,y_pos,z_pos]).transpose()

    #create velocities
    # M_enc = M_baryon * ( 1 - (1 - R / r_scale ) * np.exp( - R / r_scale ) )
    # speeds = np.sqrt(G*M_enc/R)
    # v_x = speeds*-np.sin(phi)
    # v_y = speeds*np.cos(phi)
    # v_z = np.zeros(N)

    def v_circ(R):

        x = R/halo_scale_radius
        f_x = np.log(1+x) - (x/(1+x))
        f_c = np.log(1+halo_concentration) - (halo_concentration/(1+halo_concentration))

        M_bulge = 1e10*M_sun
        bulge_scale = kpc

        # v_c_classic = np.sqrt(G* M_baryon * ( 1 - (1 - R / r_scale ) * np.exp( - R / r_scale )) / R)
        v_c_nfw = np.sqrt((G*virial_mass/R)*(f_x/f_c))
        v_c_mn = np.sqrt((G*M_baryon*R**2) / (R**2 + (r_scale + z_scale)**2)**1.5)
        v_c_hbulge = np.sqrt(G * M_bulge * R / (R + bulge_scale)**2)

        v_c_classic = np.zeros(N)
        # v_c_nfw = np.zeros(N)
        # v_c_mn = np.zeros(N)
        # v_c_hbulge = np.zeros(N)

        return np.sqrt(v_c_nfw**2 + v_c_mn**2 + v_c_hbulge**2 + v_c_classic**2)


    def sigma_R_toomre(R, M_baryon, r_scale, Q):
        Omega = v_circ(R)/R
        dlnOmega2_dlnR = np.gradient(np.log(Omega**2), np.log(R))
        kappa = np.sqrt((dlnOmega2_dlnR + 4) * Omega**2)

        sigma_disk = (M_baryon / (2*np.pi*r_scale**2)) * np.exp(R/r_scale)

        return 3.36 * G * sigma_disk * Q / kappa


    # velocity_dispersion = sigma_R_toomre(R, M_baryon, r_scale, Q=0)
    velocity_dispersion = np.zeros(N)

    v_R = np.random.normal(0, velocity_dispersion)
    v_phi = v_circ(R) + np.random.normal(0, velocity_dispersion/np.sqrt(2))

    v_z = np.random.normal(0, 0.5*velocity_dispersion)
    v_x = np.cos(phi)*v_R - np.sin(phi)*v_phi
    v_y = np.sin(phi)*v_R + np.cos(phi)*v_phi

    velocities = np.vstack([v_x,v_y,v_z]).transpose()


    #create masses
    masses = (M_baryon/N)*np.ones(N)

    halo_params = {'scale radius': halo_scale_radius, 
                   'concentration parameter': halo_concentration,
                   'virial mass': virial_mass}


    return positions, velocities, masses, halo_params

def setup_sphere(N, M_tot, radius):
    masses = (M_tot/N)*np.ones(N)
    R = (np.random.rand(N)*2*radius)-radius
    theta = np.random.rand(N)*np.pi
    phi = np.random.rand(N)*2*np.pi

    x_pos = R*np.sin(theta)*np.cos(phi)
    y_pos = R*np.sin(theta)*np.sin(phi)
    z_pos = R*np.cos(theta)
    velocities = np.zeros((N,3))

    positions = np.vstack((x_pos,y_pos,z_pos)).transpose()
    halo_params = {'scale radius': 1000, 
                   'concentration parameter': 1000,
                   'virial mass': 0}

    return positions, velocities, masses, halo_params
# ============================================================
# Plotting 
# ============================================================

def plot_3d(trajectories, unit):
    fig = plt.figure(figsize=(7,7))
    ax = fig.add_subplot(projection='3d')

    if unit == 'AU':
        for i in range(trajectories.shape[1]):
            ax.plot(trajectories[:, i, 0] / AU, trajectories[:, i, 1] / AU, trajectories[:, i, 2] / AU, linewidth=1)
        ax.set_xlabel('X (AU)', **font, fontsize=15)
        ax.set_ylabel('Y (AU)', **font, fontsize=15)
        ax.set_zlabel('', **font, fontsize=15)
    elif unit == 'kpc':
        for i in range(trajectories.shape[1]):
            ax.plot(trajectories[:, i, 0] / kpc, trajectories[:, i, 1] / kpc, trajectories[:, i, 2] / AU, linewidth=1)
        ax.set_xlabel(' '.join('X (KPC)'), **font, fontsize=14)
        ax.set_ylabel(' '.join('Y (KPC)'), **font, fontsize=14)
        ax.set_zlabel(' '.join('Z (KPC)'), **font, fontsize=14)

    # plt.title(' '.join('3D TRAJECTORIES'), **font, fontsize=16)

    for tick in ax.get_xticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(15)
    for tick in ax.get_yticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(15)
    for tick in ax.get_zticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(0)
    

    plt.savefig(os.path.join(PATH_plots,'3d'), transparent=True)

def plot_trajectories(trajectories, unit):
    fig = plt.figure(figsize=(7,7))
    ax = fig.add_subplot()

    if unit == 'AU':
        for i in range(len(trajectories[1])):
            ax.plot(trajectories[:, i, 0] / AU, trajectories[:, i, 1] / AU, linewidth=2, color='orange')
        ax.set_xlabel('', **font, fontsize=15)
        ax.set_ylabel('', **font, fontsize=15)
    elif unit == 'kpc':
        for i in range(len(trajectories[1])):
            ax.plot(trajectories[:, i, 0] / kpc, trajectories[:, i, 1] / kpc, linewidth=2)
        ax.set_xlabel('', **font, fontsize=15)
        ax.set_ylabel('', **font, fontsize=15)

    ax.minorticks_on()
    ax.tick_params('x', which='major', top=True, bottom=True, direction='in')
    ax.tick_params('y', which='major', right=True, left=True, direction='in')

    for tick in ax.get_xticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(0)
    for tick in ax.get_yticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(0)

    plt.xlim(-0.006,0.006)
    plt.ylim(-0.006,0.006)


    plt.savefig(os.path.join(PATH_plots,'trajectories'), transparent=True)

def plot_inital_final(trajectories, unit):
    fig2 = plt.figure(figsize=(7,7))
    ax2 = fig2.add_subplot()

    if unit == 'AU':
        ax2.scatter(trajectories[-1, :, 0] / AU, trajectories[-1, :, 1] / AU, s=1)
        ax2.set_xlabel(' '.join('X (AU)'), **font, fontsize=12)
        ax2.set_ylabel(' '.join('Y (AU)'), **font, fontsize=12)

    elif unit == 'kpc':
        ax2.scatter(trajectories[-1, :, 0] / kpc, trajectories[-1, :, 1] / kpc, s=1)
        ax2.set_xlabel(' '.join('X (KPC)'), **font, fontsize=12)
        ax2.set_ylabel(' '.join('Y (KPC)'), **font, fontsize=12)

    plt.title(' '.join('FINAL POSITIONS'), **font, fontsize=15)

    ax2.minorticks_on()
    ax2.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax2.tick_params('y', which='both', right=True, left=True, direction='in')

    for tick in ax2.get_xticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)
    for tick in ax2.get_yticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)
  
    plt.savefig(os.path.join(PATH_plots,'final'), transparent=True)



    fig3 = plt.figure(figsize=(7,7))
    ax3 = fig3.add_subplot()

    if unit == 'AU':
        ax3.scatter(trajectories[0, :, 0] / AU, trajectories[0, :, 1] / AU, s=1)
        ax3.set_xlabel(' '.join('X (AU)'), **font, fontsize=12)
        ax3.set_ylabel(' '.join('Y (AU)'), **font, fontsize=12)

    elif unit == 'kpc':
        ax3.scatter(trajectories[0, :, 0] / kpc, trajectories[0, :, 1] / kpc, s=1)
        ax3.set_xlabel(' '.join('X (KPC)'), **font, fontsize=12)
        ax3.set_ylabel(' '.join('Y (KPC)'), **font, fontsize=12)

    plt.title(' '.join('INITIAL POSITIONS'), **font, fontsize=15)

    ax3.minorticks_on()
    ax3.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax3.tick_params('y', which='both', right=True, left=True, direction='in')

    for tick in ax3.get_xticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)
    for tick in ax3.get_yticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)

    plt.savefig(os.path.join(PATH_plots,'initial'), transparent=True)

def plot_energies(times, KE, PE, TE):
    fig, ax1 = plt.subplots(figsize=(7, 5))

    plt.plot(times / YEAR, KE/1e35, label='Kinetic', color='k', linestyle='--')
    plt.plot(times / YEAR, PE/1e35, label='Potential', color='k', linestyle= ':')
    plt.plot(times / YEAR, TE/1e35, label='Total', color='k')

    plt.xlabel(' '.join('TIME (YEARS)'), **font, fontsize=12)
    plt.ylabel(' '.join('ENERGY (10^35 J)'), **font, fontsize=12)
    plt.title(' '.join('SYSTEM ENERGIES VS TIME'), **font, fontsize=15)

    ax1.minorticks_on()
    ax1.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax1.tick_params('y', which='both', right=True, left=True, direction='in')

    for tick in ax1.get_xticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)
    for tick in ax1.get_yticklabels():
        tick.set_fontname("Gill Sans")
        tick.set_fontsize(12)

    plt.legend(frameon=False, loc='center right', bbox_to_anchor=(0.98, 0.5))
    plt.grid(False)
    plt.savefig(os.path.join(PATH_plots,'energies'), transparent=True)



    drift = (TE - np.mean(TE)) / abs(TE[0]) * 100

    fig2, ax2 = plt.subplots(figsize=(8,4))

    plt.plot(times / YEAR, drift, color='k')
    print(f"Maximum energy change from initial value: {np.max(np.abs((TE - TE[0]) / TE[0])) * 100:.10f}%")

    plt.xlabel('Time (years)', **font, fontsize=16)
    plt.ylabel('Energy Change (%)', **font, fontsize=16)
    # plt.title(' '.join('TOTAL ENERGY CONSERVATION'), **font, fontsize=15)

    ax2.minorticks_on()
    ax2.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax2.tick_params('y', which='both', right=True, left=True, direction='in')

    for tick in ax2.get_xticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(14)
    for tick in ax2.get_yticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(14)


    fig2.subplots_adjust(bottom=0.2, left=0.2)
    plt.ylim(-0.0007,0.0007)
    plt.grid(False)
    plt.savefig(os.path.join(PATH_plots,'energycons'), transparent=True)

def plot_separation(times, trajectories, index1, index2, index3):
    e_sep = np.linalg.norm(trajectories[:, index2], axis=1)
    e_rel_sep = 100*(e_sep-np.mean(e_sep))/np.mean(e_sep)
    s_sep = np.linalg.norm(trajectories[:, index1], axis=1)
    s_rel_sep = 100*(s_sep-np.mean(s_sep))/np.mean(s_sep)
    j_sep = np.linalg.norm(trajectories[:, index3], axis=1)
    j_rel_sep = 100*(j_sep-np.mean(j_sep))/np.mean(j_sep)


    fig, ax1 = plt.subplots(figsize=[10,5])
    # plt.plot(times/YEAR, separation/AU, label='Sun-Earth Separation', color='k')
    ax1.plot(times/YEAR, s_rel_sep, label='Sun', color='steelblue')
    ax1.plot(times/YEAR,  e_rel_sep, label='Earth', color='orange')
    ax1.plot(times/YEAR, j_rel_sep, label='Jupiter', color='lime')

    
    plt.xlabel('Time (years)', **font, fontsize=17)
    plt.ylabel('Relative Separation (%)', **font, fontsize=17)
    # plt.title('Relative distances of the Earth, Sun, and Jupiter from their Barycentre', **font, fontsize=15)

    ax1.minorticks_on()

    ax1.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax1.tick_params('y', which='both', right=False, left=True, direction='in')


    for tick in ax1.get_xticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(17)
    for tick in ax1.get_yticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(17)

    plt.axhline(0, color='k', linestyle='--', alpha=0.5)
    fig.subplots_adjust(right=0.8, bottom=0.2)
    # ax1.legend(bbox_to_anchor=(1.1, 0.5), loc='upper center', frameon=False, prop={'size':10})

    plt.grid(False)
    plt.savefig(os.path.join(PATH_plots,'separation'), transparent=True)
 
def plot_anim(times, trajectories, KE, PE, step):
    rms = np.mean(np.linalg.norm(trajectories, axis=2), axis=1)


    stepped_trajectories = trajectories[::step]
    stepped_times = times[::step]
    stepped_rms = rms[::step]
    stepped_KE = KE[::step]
    stepped_PE = PE[::step]

    steps = stepped_trajectories.shape[0]

    
    print("Drawing frames...")
    x_min, x_max = np.min(trajectories[0, :, 0])/(2*kpc), np.max(trajectories[0, :, 0])/(2*kpc)
    y_min, y_max = np.min(trajectories[0, :, 1])/(2*kpc), np.max(trajectories[0, :, 1])/(2*kpc)
    z_min, z_max = np.min(trajectories[0, :, 2])/kpc, np.max(trajectories[0, :, 2])/kpc
    xyz_min = np.min([x_min, y_min, z_min])
    xyz_max = np.max([x_max, y_max, z_max])

    for n in range(steps): #loop over each time step
        print(f"Progress: {n + 1} / {steps}", end="\r")
        fig = plt.figure(figsize=(15,10))


        gs = fig.add_gridspec(
                        nrows=3,
                        ncols=2,
                        width_ratios=[1.0, 1.0], 
                        height_ratios=[1, 1, 1],
                        wspace=0.3,
                        hspace=0.3
                    )

        ax = fig.add_subplot(gs[:, 0], projection="3d")
        ax.set_xlabel("$x$ (kpc)")
        ax.set_ylabel("$y$ (kpc)")
        ax.set_zlabel("$z$ (kpc)")  # type: ignore

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_xlabel("Time (years)")
        ax2.set_ylabel("Mean Radius (kpc)")

        ax3 = fig.add_subplot(gs[1, 1])
        ax3.set_xlabel("Time (years)")
        ax3.set_ylabel('Energy (J)')


        for i in range(stepped_trajectories.shape[1]): #loop over each particle
            ax.plot(stepped_trajectories[(n-4):n, i, 0] / kpc, stepped_trajectories[(n-4):n, i, 1] / kpc, stepped_trajectories[(n-4):n, i, 2] / kpc, linewidth=1)
            ax.scatter(stepped_trajectories[n, i, 0] / kpc, stepped_trajectories[n, i, 1] / kpc, stepped_trajectories[n, i, 2] / kpc, marker="o", s=1)
            ax2.plot(stepped_times[:n] / YEAR, stepped_rms[:n] / kpc, label='RMS Radius', color='k', linestyle='-', linewidth=1)
            ax3.plot(stepped_times[:n] / YEAR, stepped_KE[:n], label='Kinetic', color='steelblue', linestyle='-', linewidth=1)
            ax3.plot(stepped_times[:n] / YEAR, stepped_PE[:n], label='Potential', color='crimson', linestyle='-', linewidth=1)
            ax3.plot(stepped_times[:n] / YEAR, (2*stepped_KE + stepped_PE)[:n], label='2T+W', color='k', linestyle='--', linewidth=1)

        ax.set_xlim3d(xyz_min, xyz_max)
        ax.set_ylim3d(xyz_min, xyz_max)
        ax.set_zlim3d(xyz_min, xyz_max)

  
        # Set equal aspect ratio to prevent distortion
        ax.set_aspect("equal")

        plt.savefig(PATH_frames / f"frames_{n:05d}.png")
        plt.close("all")
    print("\nDone!")


    print("Combining frames to gif...")

    def frames_generator():
        for i in range(steps):
            yield PIL.Image.open(PATH_frames / f"frames_{i:05d}.png")

    fps = 10
    frames = frames_generator()
    next(frames).save(
        PATH_frames / "animation.gif",
        save_all=True,
        append_images=frames,
        loop=0,
        duration=(1000 // fps),
    )

    for i in range(steps):
        (PATH_frames / f"frames_{i:05d}.png").unlink()

    print(f"Output completed! Please check {PATH_frames / 'animation.gif'}")
    print()

def plot_rms(times, trajectories, unit):
    radii = np.linalg.norm(trajectories, axis=2)
    rms = np.mean(radii, axis=1)

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(times / YEAR, rms / kpc, label='RMS Radius', color='k', linestyle='-')

    ax1.set_xlabel('Time (years)')
    ax1.set_ylabel('Radius (kpc)')

    plt.grid(False)
    plt.savefig(os.path.join(PATH_plots,'rms_radius'), transparent=True)


# ============================================================
# Main
# ============================================================
def main():
    # SEJ
    # positions, velocities, masses, halo_params = setup_sun_earth_jupiter()

    # sphere
    # positions, velocities, masses, halo_params = setup_sphere(100, 6e10*M_sun, 0.5*kpc)

    #Disk Galaxy
    positions, velocities, masses, halo_params = setup_galaxy(N=400,
                                                 M_baryon=6e10*M_sun, 
                                                 r_scale=3.0*kpc,
                                                 z_scale=0.3*kpc,
                                                 halo_scale_radius=20*kpc,
                                                 halo_concentration=10,
                                                 virial_mass=1e12*M_sun)



    

    years = 100000000
    dt = YEAR*100000
    steps = int(years * YEAR / dt)
    record_every = 1
    softening=kpc

    print(f"{years} years with dt={dt:.0f}s ")
    result = leapfrog(positions, velocities, masses, dt, steps, halo_params, softening, record_every=record_every)
    trajectories, speeds, times = result["trajectories"], result["speeds"], result["times"]
    KE, PE, TE = result["KE"], result["PE"], result["TE"]


    # plot_3d(trajectories, unit='kpc')
    # plot_trajectories(trajectories, unit='kpc')
    plot_inital_final(trajectories, unit='kpc')

    # plot_separation(times, trajectories, 0, 1, 2)
    plot_rms(times, trajectories, unit='kpc')
    plot_energies(times, KE, PE, TE)

    plot_anim(times, trajectories, KE, PE, step=10)

dts = [(1/128),(1/64),(1/32),(1/16),(1/8),(1/4),(1/2),1,2,4,8,16,32,64]

def multi(dts):
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot()
    energy_drifts = np.zeros(len(dts))
    sep_drifts = np.zeros(len(dts))

    for i in range(len(dts)):
        positions, velocities, masses, halo_params = setup_sun_earth_jupiter()
        years = 10
        dt = dts[i]*DAY
        steps = int(years * YEAR / dt)
        record_every = 1
        softening=0.0

        print(f"{years} years with dt={dt:.0f}s ")

        result = leapfrog(positions, velocities, masses, dt, steps, halo_params, softening, record_every=record_every)
        TE, trajectories = result["TE"], result["trajectories"]
        separation = np.linalg.norm(trajectories[:,1],axis=1)
        e_rel_sep = np.max(np.abs((separation-np.mean(separation))/np.mean(separation)))*100
        drift = np.max(np.abs((TE - np.mean(TE)) / np.mean(TE))) * 100
        energy_drifts[i] = drift
        sep_drifts[i] = e_rel_sep




    grad = (np.log(energy_drifts[6])-np.log(energy_drifts[0])) / (np.log(dts[6])-np.log(dts[0]))
    c = np.log(energy_drifts[4])-grad*np.log(dts[4])

    c_log = np.exp(c)

    print(grad)
    print(c_log)
    
    xs = np.linspace(0.005,300,50)
    ys = np.power(xs,grad)*c_log

    plt.scatter(dts, energy_drifts, facecolors='none', edgecolors='k', s=50, label='Energy Drift')
    plt.plot(xs,ys, color='k', linestyle='--', label='Quadratic fit')
    plt.axvline(2, color='crimson', linestyle='--', label='Critical dt')

    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('Time Step (Log Days)', **font, fontsize=16)
    plt.ylabel('Relative Change (%)', **font, fontsize=16)

    ax.minorticks_on()

    ax.tick_params('x', which='both', top=True, bottom=True, direction='in')
    ax.tick_params('y', which='both', right=False, left=True, direction='in')

    for tick in ax.get_xticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(16)
    for tick in ax.get_yticklabels():
        tick.set_fontname("Hiragino Maru Gothic Pro")
        tick.set_fontsize(16)

    fig.subplots_adjust(left=0.2, bottom=0.2)

    plt.legend(frameon=False, loc='upper left', fontsize=12)

    plt.savefig(os.path.join(PATH_plots,'drifts'), transparent=True)

# multi(dts)

if __name__ == "__main__":
    main()

    