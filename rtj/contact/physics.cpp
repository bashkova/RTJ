// Contact stage 2: reuse the accepted stage-3 projection verbatim. This is
// one translation unit, the original source and its public ABI are unchanged.
#include "../collective/agent_physics.cpp"
#include <limits>

namespace {
constexpr double R = .5 * D, CONTACT = 1.10 * D;
constexpr int WIDTH = 3*NMAX;
enum Model { M0, M3, M4, M4W };

// Non-overlapping discs and the circular wall have a planar contact graph
// (include the exterior as one vertex). Abort rather than truncate any edge.
struct Edge {
    int i, j;
    double x, y;  // tangent for i, reversed for j
    double before;

    // z consists of triples (vx, vy, r*omega). A wall row has only one block.
    double apply(const double* z) const {
        const double* a=z+3*i;
        if (j<0) return x*a[0]+y*a[1]+a[2];
        const double* b=z+3*j;
        return x*(a[0]-b[0])+y*(a[1]-b[1])+a[2]+b[2];
    }
    void add(double* z, double scale) const {
        double* a=z+3*i;
        a[0]+=scale*x; a[1]+=scale*y; a[2]+=scale;
        if (j<0) return;
        double* b=z+3*j;
        b[0]-=scale*x; b[1]-=scale*y; b[2]+=scale;
    }
    // Distinct rows can only share one disc.
    double dot(const Edge& other) const {
        if (i==other.i || (j>=0 && j==other.j)) return 1.+x*other.x+y*other.y;
        if (i==other.j || j==other.i) return 1.-x*other.x-y*other.y;
        return 0.;
    }
};

struct Log {
    double* trace;
    long long capacity;
    long long count=0;
    double err=0., low[2]={}, high[2]={}, ssq[2]={};

    bool record(long long h, const Edge& edge, double after, double mu) {
        const double s[2]={edge.before,after};
        for (int i=0;i<2;++i) {
            low[i]=count ? std::min(low[i],s[i]) : s[i];
            high[i]=count ? std::max(high[i],s[i]) : s[i];
            ssq[i]+=s[i]*s[i];
            if (!std::isfinite(ssq[i])) return false;
        }
        const double residual=std::abs(after-(1.-mu)*edge.before);
        err=std::max(err,residual);
        if (count<capacity) {
            trace[0]=double(h); trace[1]=edge.i; trace[2]=edge.j;
            trace[3]=edge.before; trace[4]=after;
            trace+=5;
        }
        ++count;
        return true;
    }
    void export_stats(double* out) const {
        out[0]=double(count); out[1]=err;
        for (int i=0;i<2;++i) {
            out[2+3*i]=count ? low[i] : std::numeric_limits<double>::quiet_NaN();
            out[3+3*i]=count ? high[i] : std::numeric_limits<double>::quiet_NaN();
            out[4+3*i]=ssq[i];
        }
    }
};

// Fused broad-phase and contact detection. The diagnostic cutoff used by M3
// and the physical touching cutoff used by M4 require different neighbour lists.
struct Neighbours {
    XY anchor[NMAX];
    Mask near[NMAX];
    bool valid=false;

    void refresh(const Discs& d, double cutoff) {
        if (d.n<=8) return;
        if (valid) for (int i=0;i<d.n;++i)
            if (dist2(d.p[i],anchor[i])>=sq(SKIN/2)) {valid=false; break;}
        if (valid) return;
        for (int i=0;i<d.n;++i) {
            anchor[i]=d.p[i];
            near[i]=0;
            for (int j=0;j<i;++j)
                if (dist2(d.p[i],d.p[j])<=sq(cutoff+SKIN)) near[i]|=bit(j);
        }
        valid=true;
    }
    Mask candidates(int i) const {return valid ? near[i] : bit(i)-1;}
};

struct Contact {
    Edge rows[WIDTH];
    int m;
    double basis[WIDTH][WIDTH];
    Neighbours list;

    // Compute Pz = B^T (B B^T)^+ Bz, the orthogonal projection onto row(B).
    // For independent rows use Cholesky. All constraints are solved together.
    bool solve(double* proj) {
        double rhs[WIDTH];
        for (int a=0;a<m;++a) {
            double* l=basis[a];
            const Edge& e=rows[a];
            double diag=e.j<0 ? 2. : 4., r=e.before;
            for (int b=0;b<a;++b) {
                double d=e.dot(rows[b]);
                for (int k=0;k<b;++k) d-=l[k]*basis[b][k];
                l[b]=d*basis[b][b];
                diag-=sq(l[b]);
                r-=l[b]*rhs[b];
            }
            if (diag<1e-10) return false;
            l[a]=1./std::sqrt(diag);
            rhs[a]=r*l[a];
        }
        for (int a=m-1;a>=0;--a) {
            double r=rhs[a];
            for (int b=a+1;b<m;++b) r-=basis[b][a]*rhs[b];
            rhs[a]=r*basis[a][a];
            rows[a].add(proj,rhs[a]);
        }
        return true;
    }

    // Orthogonal basis with a second pass for dependent constraints. Avoid
    // regularization: dropping the null space preserves every feasible slip.
    void orthogonal(int width, const double* z, double* proj) {
        std::fill_n(proj,width,0.);
        int rank=0;
        for (int a=0;a<m;++a) {
            double* u=basis[rank];
            std::fill_n(u,width,0.);
            rows[a].add(u,1.);
            for (int pass=0;pass<2;++pass) for (int b=0;b<rank;++b) {
                const double* v=basis[b];
                double dot=0.;
                for (int k=0;k<width;++k) dot+=u[k]*v[k];
                for (int k=0;k<width;++k) u[k]-=dot*v[k];
            }
            double norm=0., q=0.;
            for (int k=0;k<width;++k) norm+=sq(u[k]);
            if (norm<=1e-24) continue;
            const double scale=1./std::sqrt(norm);
            for (int k=0;k<width;++k) {u[k]*=scale; q+=u[k]*z[k];}
            for (int k=0;k<width;++k) proj[k]+=q*u[k];
            ++rank;
        }
    }

    int friction(const Discs& d, XY* v, double* omega, bool wall, double mu,
                 long long h, Log& log) {
        m=0;
        list.refresh(d,D+TOL);
        Mask active=0, duplicate=0;
        for (int i=0;i<d.n;++i) {
            Mask pairs=list.candidates(i);
            while (pairs) {
                const int j=__builtin_ctzll(pairs);
                pairs&=pairs-1;
                const double dx=d.p[j].x-d.p[i].x, dy=d.p[j].y-d.p[i].y;
                const double r2=sq(dx)+sq(dy);
                if (r2>sq(D+TOL)) continue;
                if (m>=WIDTH) return -5;
                const double dist=std::sqrt(r2);
                rows[m++]={i,j,-dy/dist,dx/dist,0.};
                const Mask ends=bit(i)|bit(j);
                duplicate|=active&ends; active|=ends;
            }
            if (wall && sq(d.p[i].x)+sq(d.p[i].y)>=sq(std::max(d.radius-TOL,0.))) {
                const double r=std::sqrt(sq(d.p[i].x)+sq(d.p[i].y));
                if (m>=WIDTH || !(r>0.)) return -5;
                rows[m++]={i,-1,-d.p[i].y/r,d.p[i].x/r,0.};
                duplicate|=active&bit(i); active|=bit(i);
            }
        }
        if (!m) return 0;
        double z[WIDTH],proj[WIDTH];
        for (Mask pending=active;pending;pending&=pending-1) {
            const int i=__builtin_ctzll(pending);
            z[3*i]=v[i].x; z[3*i+1]=v[i].y; z[3*i+2]=R*omega[i];
        }
        for (int a=0;a<m;++a) rows[a].before=rows[a].apply(z);
        if (mu>0.) {
            std::fill_n(proj,3*d.n,0.);
            if (!duplicate) {
                for (int a=0;a<m;++a) {
                    const Edge& e=rows[a];
                    e.add(proj,e.before/(e.j<0 ? 2. : 4.));
                }
            } else {
                bool full=solve(proj);
                for (int a=0;a<m && full;++a)
                    full=std::abs(rows[a].apply(proj)-rows[a].before)<1e-10;
                if (!full) {
                    for (int i=0;i<d.n;++i)
                        if (!(active&bit(i))) std::fill_n(z+3*i,3,0.);
                    orthogonal(3*d.n,z,proj);
                }
            }
            for (Mask pending=active;pending;pending&=pending-1) {
                const int i=__builtin_ctzll(pending);
                v[i].x=z[3*i]-=mu*proj[3*i];
                v[i].y=z[3*i+1]-=mu*proj[3*i+1];
                omega[i]-=mu*proj[3*i+2]/R;
                z[3*i+2]=R*omega[i];
            }
        }
        for (int a=0;a<m;++a)
            if (!log.record(h,rows[a],rows[a].apply(z),mu)) return -3;
        return log.err<1e-8 ? 0 : -6;
    }

    Mask touching(const Discs& d) {
        list.refresh(d,CONTACT);
        Mask near=0;
        for (int i=1;i<d.n;++i) {
            Mask pairs=list.candidates(i);
            while (pairs) {
                const int j=__builtin_ctzll(pairs);
                pairs&=pairs-1;
                if (dist2(d.p[i],d.p[j])<sq(CONTACT)) near|=bit(i)|bit(j);
            }
        }
        return near;
    }
};
}  // namespace

extern "C" int contact_rollout(int steps, int n, double radius, const double* initial,
                         const double* spin, const double* params, const double* phase,
                         const double* noise, int model, double value, double tau0,
                         double* pos, double* angle, double* rate, double* stats,
                         long long capacity, double* trace) {
    if (n<1 || n>NMAX) return -4;
    Discs d(n,radius,false);
    Contact contact;
    Log log{trace,capacity};
    XY v[NMAX]={}, proposed[NMAX], drive[NMAX];
    double omega[NMAX], base_omega[NMAX], integral[NMAX];
    bool changed[NMAX];
    long long age[NMAX]={};
    const bool friction=model==M4 || model==M4W;
    const bool drag=model==M3 && value>0.;
    d.reset(initial);
    if (int err=d.project()) return err;
    for (int i=0;i<n;++i) {
        pos[2*i]=d.p[i].x; pos[2*i+1]=d.p[i].y;
        angle[i]=phase[i]; omega[i]=params[5*i+3];
    }
    for (int t=0;t<steps;++t) {
        for (int i=0;i<n;++i) {
            const double *q=params+5*i, *eps=noise+3*i;
            const double forward=q[1]+eps[0], lateral=spin[i]*(q[2]+eps[1]);
            const double c=std::cos(angle[i]), s=std::sin(angle[i]);
            proposed[i].x=q[0]*v[i].x+c*forward-s*lateral;
            proposed[i].y=q[0]*v[i].y+s*forward+c*lateral;
            if (drag) drive[i]={c*q[1]-s*(spin[i]*q[2]), s*q[1]+c*(spin[i]*q[2])};
            omega[i]=q[3]+q[4]*(omega[i]-q[3])+eps[2];
            base_omega[i]=omega[i];
            changed[i]=false;
            integral[i]=0.;
        }
        if (!friction && !drag) {
            if (int err=d.advance(proposed)) return err;
        } else for (int h=0;h<10;++h) {
            if (friction) {
                if (int err=contact.friction(d,proposed,omega,model==M4W,value,
                                              10LL*t+h,log)) return err;
            }
            const Mask near=drag ? contact.touching(d) : 0;
            for (int i=0;i<n;++i) {
                XY u=proposed[i];
                if (drag) {
                    if (near&bit(i)) {
                        const double f=value*std::min(SUB*age[i]/tau0,1.);
                        u.x-=f*drive[i].x;
                        u.y-=f*drive[i].y;
                        ++age[i];
                    } else age[i]=0;
                }
                d.p[i].x+=SUB*u.x;
                d.p[i].y+=SUB*u.y;
                d.check(i);
                changed[i]|=omega[i]!=base_omega[i];
                integral[i]+=SUB*omega[i];
            }
            if (int err=d.project()) return err;
        }
        for (int i=0;i<n;++i) {
            // Use one operation for unchanged rates, identical to M0.
            rate[i]=changed[i] ? integral[i]/DT : omega[i];
            angle[n+i]=angle[i]+(changed[i] ? integral[i] : DT*omega[i]);
            if (!std::isfinite(angle[n+i])) return -3;
            v[i].x=(d.p[i].x-pos[2*i])/DT;
            v[i].y=(d.p[i].y-pos[2*i+1])/DT;
            pos[2*n+2*i]=d.p[i].x;
            pos[2*n+2*i+1]=d.p[i].y;
        }
        pos+=2*n; angle+=n; rate+=n; noise+=3*n;
    }
    log.export_stats(stats);
    return d.peak;
}
