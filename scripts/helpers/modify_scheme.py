import numpy as np
import re
from typing import List
import yaml
import os

class scheme_modifier:
    """ The class contains the following functions:
            __init__:                   initialise parameters
            reduce_by_species:          reduce scheme given species names
            add_species:                add new species to the scheme
            add_reactions:              add new reactions to the scheme  
            @static extract_species:    extract species from a reaction equation (string)
            idx_to_species:             convert species indices to species names
            output:                     output the scheme into '.yaml' file
            scheme_info:                print number of species and reactions in the scheme
    """

    def __init__(self, file_name):
        self.orig_scheme_name = file_name
        with open(self.orig_scheme_name, 'r') as f:
            self.scheme = yaml.safe_load(f)
        self.species_names = np.array([self.scheme['species'][i]['name'] for i in range(len(self.scheme['species']))])
        self.reactions = np.array([self.scheme['reactions'][i]['equation'] for i in range(len(self.scheme['reactions']))])
        
    def reduce_species(self, remove_species_names):
        # ===== Convert species_names to an array of species names =====
        if isinstance(remove_species_names, str):
            remove_species_names = np.array([remove_species_names])
        elif isinstance(remove_species_names, np.ndarray):
            remove_species_names = remove_species_names.astype(str)
        elif isinstance(remove_species_names, list):
            remove_species_names = np.array(remove_species_names, dtype=str)
        
        # ===== Remove species from 'phases->species' =====
        self.scheme['phases'][0]['species'] = [s for s in self.scheme['phases'][0]['species'] if s not in remove_species_names]
        # Remove species from 'species' sub-dictionary
        self.scheme['species'] = [s for s in self.scheme['species'] if s['name'] not in remove_species_names]
        self.species_names = np.array([self.scheme['species'][i]['name'] for i in range(len(self.scheme['species']))])  # update self.species_names
        
        # ===== Remove reactions containing any 'species_names' and remove key-value pairs in 'efficiencies' for removed species =====
        reactions = []   # initialise an empty list to store reactions
        for reaction in self.scheme['reactions']:
            participants = self.extract_species(reaction['equation'])
            if any(sp in remove_species_names for sp in participants):
                continue
            if 'efficiencies' in reaction:
                # Remove efficiencies for removed species
                reaction['efficiencies'] = {k: v for k, v in reaction['efficiencies'].items() if k not in remove_species_names}
                
                if not reaction['efficiencies']:  # If efficiencies become empty, remove the key
                    continue
            
            reactions.append(reaction)
        self.scheme['reactions'] = reactions  # update the 'reactions' sub-dictionary
        
        # ===== Edit 'elements' in 'phases' =====
        elements = set()  # Use a set to collect unique elements
        for species in self.scheme['species']:
            elements = elements.union(set(species['composition'].keys()))
        elements = list(elements)  # Convert set back to list
        self.scheme['phases'][0]['elements'] = elements  # update the 'elements

    def add_species(self, species):
        """Add a new species to the scheme."""
        # ===== convert the input 'species' to an array of species dictionaries =====         
        if isinstance(species, dict):
            species = np.array([species], dtype=object)
        elif isinstance(species, list):
            species = np.array(species, dtype=object)
        elif isinstance(species, np.ndarray):
            if species.dtype != object:
                species = species.astype(object)  # ensure consistent type
                
        # ===== use for loop to add species =====
        required_keys = {'name', 'composition', 'transport', 'thermo'}  # require species to have these keys
        for sp in species:
            if sp['name'] in self.scheme['phases'][0]['species']: # check if this species has already been added
                print(f"{sp['name']} is not added. \t Error: Species already exists in the scheme")
                continue
            elif required_keys.issubset(sp.keys()):
                # -- 1. add 'sp' to 'species' sub-dictionary --
                self.scheme['species'].append(sp)
                # -- 2. edit phase -> 'species' & phase -> 'elements' --
                self.scheme['phases'][0]['species'].append(sp['name'])
                elements = set(self.scheme['phases'][0]['elements'])
                elements = elements.union(set(sp['composition'].keys()))
                self.scheme['phases'][0]['elements'] = list(elements)
                self.species_names = np.array([self.scheme['species'][i]['name'] for i in range(len(self.scheme['species']))])  # update self.species_names
            else:
                print(f"{sp['name']} is not added. \t Error: Missing required keys")
                continue
            
    def add_reactions(self, reactions):
        ''' Add new reactions to the scheme'''
        # ===== convert the input 'reactions' to an array of reaction dictionaries =====
        if isinstance(reactions, dict):
            reactions = np.array([reactions], dtype=object)
        elif isinstance(reactions, list):
            reactions = np.array(reactions, dtype=object)
        elif isinstance(reactions, np.ndarray):
            if reactions.dtype != object:
                reactions = reactions.astype(object)
        
        # ===== use for loop to add reactions =====
        required_keys = {'equation', 'rate-constant'}  # require reactions to have these keys
        for reac in reactions:
            s_in_reac = self.extract_species(reac['equation'])  # extract species from the reaction equation
            if reac['equation'] in self.reactions:  # check if this reaction has already in the scheme
                print(f"{reac['equation']} is not added. \t Error: Reaction already exists")
                continue
            elif set(s_in_reac).issubset(self.species_names):
                if required_keys.issubset(reac.keys()):
                    # -- add 'reac' to 'reactions' sub-dictionary --
                    self.scheme['reactions'].append(reac)
                else:
                    print(f"{reac['equation']} is not added. \t Error: incomplete reaction info")
                    continue
            else:
                print(f"{reac['equation']} is not added. \t Error: Specie(s) in reaction not found")
                print('add species using \'add_species()\'')
                continue
        
    @staticmethod    
    def extract_species(eq: str) -> np.ndarray:
        """
        Extract unique species from a reaction equation string, preserving order.
        
        - Treat '(+M)' as '+ M'
        - Ignore stoichiometric coefficients like '2' in '2 O'
        - Merge reactants and products into a single list (no duplicates)
        """
        # Compile regex patterns locally
        ARROW_RE = re.compile(r'\s*(?:<=>|<->|->|=>|=)\s*')
        COEFF_RE = re.compile(r'^\s*(?:\d+(?:\.\d+)?|\.\d+)\s*')  # 2, 2.0, .5, etc.
        PLUS_M_PAREN_RE = re.compile(r'\(\s*\+\s*M\s*\)', flags=re.IGNORECASE)
        
        # Normalize '(+M)' -> '+ M'
        s = PLUS_M_PAREN_RE.sub(' + M ', eq)

        # Split into left/right sides
        parts = ARROW_RE.split(s, maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Could not find a reaction arrow in: {eq!r}")
        left, right = parts

        def parse_side(side: str) -> List[str]:
            species = []
            for term in side.split('+'):
                t = term.strip()
                if not t:
                    continue
                # Remove leading coefficient
                t = COEFF_RE.sub('', t)
                t = t.strip()
                # Remove surrounding parentheses if any remain
                if t.startswith('(') and t.endswith(')'):
                    t = t[1:-1].strip()
                if t:
                    species.append(t)
            return species

        # Merge both sides into one list
        all_species = parse_side(left) + parse_side(right)

        # Deduplicate while preserving order
        seen = set()
        unique_species = []
        for sp in all_species:
            if sp not in seen:
                seen.add(sp)
                unique_species.append(sp)

        return np.array(unique_species)
        
    def idx_to_species(self, species_idx):
        '''cconvert indices to species names. Species_idx can be int, list, or numpy array.'''
        if isinstance(species_idx, (int, np.integer)):
            indices = [species_idx]
        elif isinstance(species_idx, np.ndarray):
            indices = species_idx.tolist()
        elif isinstance(species_idx, list):
            indices = species_idx
        reduce_species = np.array(self.species_names[[i for i in indices]])
        return reduce_species
        
    def output(self, file_name=None):
        """Output the modified scheme to a YAML file."""
        if file_name is None:
            # base name like "<orig>_reduce"
            base = os.path.splitext(self.orig_scheme_name)[0] + "_reduce"
            counter = 0
            while True:
                suffix = f"({counter})" if counter else ""
                candidate = f"{base}{suffix}.yaml"
                if not os.path.exists(candidate):
                    file_name = candidate
                    break
                counter += 1

        with open(file_name, "w") as f:
            yaml.dump(self.scheme, f, default_flow_style=False, sort_keys=False)
            
    def scheme_info(self):
        """Print basic information about the scheme."""
        print(f"Scheme name: {self.orig_scheme_name}")
        print(f"Number of species: {len(self.scheme['species'])}")
        print(f"Number of reactions: {len(self.scheme['reactions'])}")
