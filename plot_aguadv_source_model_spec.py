"""
Plot the theoretical power spectra of the volume change and the far-field displacement of
a volumetric dipole event (AGU Advances).

Adapted from radiation_spectrum.m, but showing power spectra in dB instead of amplitude
spectra, and the volume change of the event instead of the hammer shot.
"""

from argparse import ArgumentParser

from matplotlib.pyplot import subplots
from numpy import amax, exp, logspace, pi, sin

from utils_basic import power2db
from utils_plot import format_norm_psd_ylabels, save_figure


def get_volume_change_amplitude_spectrum(freqax, tau):
    """
    Peak-normalized amplitude spectrum of the volume change of each source in the dipole.

    The volume change is a Gaussian in time, s(t) = A * exp(-(t - t0)^2 / (2 * tau^2)), so
    S(omega) ~ exp(-omega^2 * tau^2 / 2).
    """
    omega = 2 * pi * freqax
    amplitude = exp(-(omega**2) * tau**2 / 2)
    return amplitude / amax(amplitude)


def get_dipole_amplitude_spectrum(freqax, tau, separation, direction_cosine, velocity):
    """
    Peak-normalized far-field displacement amplitude spectrum of a volumetric dipole.

    The two opposite volume sources share the same Gaussian volume change and are separated
    by a small distance, which multiplies the volume change spectrum by
    |sin(omega * d * g / (2 * c))|.
    """
    omega = 2 * pi * freqax
    dipole_factor = abs(sin(omega * separation * direction_cosine / 2 / velocity))
    amplitude = get_volume_change_amplitude_spectrum(freqax, tau) * dipole_factor
    return amplitude / amax(amplitude)


def main():
    parser = ArgumentParser(
        description=(
            "Plot the theoretical power spectra of the volume change and the far-field "
            "displacement of a volumetric dipole event (AGU Advances)"
        ),
    )
    parser.add_argument("--tau_event", type=float, default=0.002, help="Duration of the crack volume change (s)")
    parser.add_argument("--separation", type=float, default=0.1, help="Volume source separation distance (m)")
    parser.add_argument("--direction_cosine", type=float, default=1.0, help="Directional cosine (n dot gamma)")
    parser.add_argument("--velocity", type=float, default=300.0, help="Seismic wave speed (m/s)")
    parser.add_argument("--min_freq_plot", type=float, default=10.0, help="Minimum frequency to plot (Hz)")
    parser.add_argument("--max_freq_plot", type=float, default=500.0, help="Maximum frequency to plot (Hz)")
    parser.add_argument("--min_db", type=float, default=-45.0, help="Y-axis minimum (dB)")
    parser.add_argument("--max_db", type=float, default=5.0, help="Y-axis maximum (dB)")
    parser.add_argument("--figwidth", type=float, default=8.0)
    parser.add_argument("--figheight", type=float, default=8.0)
    parser.add_argument("--linewidth", type=float, default=3.0)
    parser.add_argument("--fontsize", type=float, default=14.0)
    parser.add_argument("--figname", type=str, default="aguadv_source_model_spec.png", help="Output figure filename")
    args = parser.parse_args()

    tau_event = args.tau_event
    separation = args.separation
    direction_cosine = args.direction_cosine
    velocity = args.velocity
    min_freq_plot = args.min_freq_plot
    max_freq_plot = args.max_freq_plot
    min_db = args.min_db
    max_db = args.max_db
    figwidth = args.figwidth
    figheight = args.figheight
    linewidth = args.linewidth
    fontsize = args.fontsize
    figname = args.figname

    # Compute the amplitude spectra
    freqax = logspace(0, 3, 1000)
    amplitude_volume = get_volume_change_amplitude_spectrum(freqax, tau_event)
    amplitude_event = get_dipole_amplitude_spectrum(
        freqax, tau_event, separation, direction_cosine, velocity,
    )

    # Convert to power spectra in dB
    power_volume_db = power2db(amplitude_volume**2)
    power_event_db = power2db(amplitude_event**2)

    # Plot the power spectra
    fig, ax = subplots(figsize=(figwidth, figheight))
    ax.plot(
        freqax, power_volume_db,
        color="tab:blue", linestyle="--", linewidth=linewidth, label=r"Volume change, $\Delta V$",
    )
    ax.plot(
        freqax, power_event_db,
        color="tab:blue", linestyle="-", linewidth=linewidth, label=r"Far-field displacement, $u$",
    )

    ax.set_xscale("log")
    ax.set_xlim(min_freq_plot, max_freq_plot)
    ax.set_ylim(min_db, max_db)
    ax.set_box_aspect(1)
    ax.grid(True, linestyle="--", alpha=0.5, which="major")
    ax.grid(True, linestyle=":", alpha=0.5, which="minor")

    ax.set_xlabel("Frequency (Hz)", fontsize=fontsize)
    ax.tick_params(axis="x", labelsize=fontsize)
    format_norm_psd_ylabels(ax, plot_axis_label=False, tick_label_size=fontsize)
    ax.set_ylabel("Normalized power (dB)", fontsize=fontsize)
    ax.legend(fontsize=fontsize)

    print(f"Saving figure to {figname}...")
    save_figure(fig, figname)


if __name__ == "__main__":
    main()
